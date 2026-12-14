"""GGUF i-quant routed experts for V4.1-1017 in our gfx1030 vLLM (arm-only, DSV4_KP_IQ=1).

Model dir = iq2port/make_iq_model.py output: original dense/Engram tensors (REAP192 shards, symlinked), full 384-expert router
(kp-iq-router.safetensors) and kp_iq_manifest.json pointing at the routed-expert bytes inside the GSQ-RCO GGUF files.

What this hook does
  1. weights iterator filter: only tensors named in model.safetensors.index.json are yielded (drops REAP192's pruned experts/router).
  2. Mxfp4MoEMethod.create_weights for main-model routed experts (prefix layers.N.ffn.experts): tiny placeholder params only.
  3. Mxfp4MoEMethod.process_weights_after_loading: read this rank's experts (expert_map) from the GGUF, place each layer's
     w1/w3/w2 byte tensors in VRAM (first layers, up to DSV4_KP_IQ_VRAM_GB per rank) or in the pinned pool (UVA, zero-copy),
     attach them to a placeholder w13_weight as ._kp_iq, then build the normal modular MoE kernel (shared experts, EP, finalize).
  4. RDNA2Mxfp4MoEExperts.apply: when w1 carries ._kp_iq, run kp_iq.moe_gemv_e (graph-safe, deterministic) with the same
     activation semantics as _apply_bf16_fast: fp8 Q/DQ of inputs, BF16 projection boundary, FP32 SwiGLU (+clamp), router weight
     before the second Q/DQ, per-route BF16 rounding, then a fixed-order top-k sum.
Env: DSV4_KP_IQ=1, DSV4_KP_IQ_LIB=<kp_iq .so>, DSV4_KP_IQ_DIR=<model dir>, DSV4_KP_IQ_VRAM_GB (default 18), DSV4_KP_IQ_SELFCHECK=N
(first N calls per rank: compare against a dequant->fp64 reference of the same routes and log rel err).
"""
import json, os, re, sys
import numpy as np
import torch

_S = {'layers': 0, 'vram_bytes': 0, 'host_bytes': 0, 'calls': 0, 'checks': 0, 'hot': 0, 'cold': 0}
_HIST = {}
_LAYER_RE = re.compile(r'(?:^|\.)layers\.(\d+)\.ffn\.experts$|(?:^|\.)layers\.(\d+)\.ffn\.experts\.')


def _log(m):
    sys.stderr.write('[kp-v41-iq] %s\n' % m); sys.stderr.flush()


def _rank():
    try:
        import torch.distributed as d
        return d.get_rank() if d.is_initialized() else 0
    except Exception:
        return 0


def _dir():
    return os.environ['DSV4_KP_IQ_DIR']


_MAN = {}


def _manifest():
    if not _MAN:
        _MAN.update(json.load(open(os.path.join(_dir(), 'kp_iq_manifest.json'))))
    return _MAN


def _lib():
    if not hasattr(torch.ops, 'kp_iq') or not hasattr(torch.ops.kp_iq, 'moe_gemv_e'):
        torch.ops.load_library(os.environ['DSV4_KP_IQ_LIB'])
    return torch.ops.kp_iq


def _layer_idx(layer):
    name = getattr(layer, 'layer_name', '') or getattr(layer, 'prefix', '') or ''
    if 'mtp' in name:
        return None
    m = re.search(r'layers\.(\d+)\.ffn', name)
    return int(m.group(1)) if m else None


# ---------------- 1. iterator filter ----------------

def _local_dynamic_fp8_qdq(x, block_size=128):
    """Bit-identical copy of the 0.31 fork's rdna2_mxfp4_moe._dynamic_fp8_qdq (absent upstream in 0.34)."""
    n = x.shape[-1]
    blocks = x.float().reshape(-1, n // block_size, block_size)
    amax = blocks.abs().amax(dim=-1).clamp_min(1e-4)
    scale = torch.exp2(torch.ceil(torch.log2(amax / 448.0)))
    scale = scale.to(torch.float8_e8m0fnu).float()
    quantized = (blocks / scale.unsqueeze(-1)).clamp(-448.0, 448.0)
    quantized = quantized.to(torch.float8_e4m3fn)
    return (quantized.float() * scale.unsqueeze(-1)).reshape_as(x)


def _qdq(R, x):
    return getattr(R, '_dynamic_fp8_qdq', _local_dynamic_fp8_qdq)(x)

def install_iterator_filter():
    from vllm.model_executor.model_loader import weight_utils as W
    keep = json.load(open(os.path.join(_dir(), 'model.safetensors.index.json')))['weight_map']   # name -> owning file
    orig = W.safetensors_weights_iterator

    def filtered(hf_weights_files, *a, **k):
        # file-aware: a name is taken only from the file the hybrid index assigns it to (REAP shards also hold
        # same-named 192-expert router tensors that must not shadow kp-iq-router.safetensors)
        dropped = 0
        for f in hf_weights_files:
            base = os.path.basename(f)
            for name, t in orig([f], *a, **k):
                if keep.get(name) == base:
                    yield name, t
                else:
                    dropped += 1
        _log('iterator: dropped %d tensors not owned by their file in the hybrid index' % dropped)
    W.safetensors_weights_iterator = filtered
    try:
        from vllm.model_executor.model_loader import default_loader as D
        if getattr(D, 'safetensors_weights_iterator', None) is orig:
            D.safetensors_weights_iterator = filtered
    except Exception:
        pass
    _log('iterator filter installed (%d names)' % len(keep))


# ---------------- 2./3. MoE method ----------------
def _read_experts(ent, glob_ids):
    E, N, RB = ent['shape']
    mm = np.memmap(ent['file'], dtype=np.uint8, mode='r', offset=ent['data_offset'], shape=(E, N, RB))
    ids = np.asarray(glob_ids)
    out = np.empty((len(ids), N, RB), dtype=np.uint8)
    # contiguous runs (EP gives each rank a contiguous block) -> few large sequential reads from NFS
    i = 0
    while i < len(ids):
        j = i
        while j + 1 < len(ids) and ids[j + 1] == ids[j] + 1:
            j += 1
        out[i:j + 1] = mm[ids[i]:ids[j] + 1]
        i = j + 1
    del mm
    return torch.from_numpy(out)


def _hist_add(L, ids, n_glob):
    h = _HIST.get(L)
    if h is None:
        h = _HIST[L] = torch.zeros(n_glob, dtype=torch.int64, device=ids.device)
    h.index_add_(0, ids.clamp(0, n_glob - 1), torch.ones_like(ids))     # graph-safe; integer adds are order-independent


def _hist_dump():
    d = os.environ.get('DSV4_KP_IQ_HIST')
    if not d or not _HIST:
        return
    os.makedirs(d, exist_ok=True)
    p = os.path.join(d, 'hist-rank%d.json' % _rank())
    json.dump({str(k): v.cpu().tolist() for k, v in _HIST.items()}, open(p + '.tmp', 'w')); os.replace(p + '.tmp', p)


def _balanced_partition(L, n_glob, per_rank, n_ranks=4):
    """Per-layer expert->rank placement balancing router mass (LPT with a 'per_rank' cardinality cap); same on every rank
    (deterministic: ties broken by expert id). None without a histogram."""
    d = os.environ.get('DSV4_KP_IQ_HOT_HIST')
    if not d:
        return None
    import glob as _g
    tot = None
    for f in _g.glob(os.path.join(d, 'hist-rank*.json')):
        h = json.load(open(f)).get(str(L))
        if h is not None:
            t = np.asarray(h, dtype=np.float64); tot = t if tot is None else tot + t
    if tot is None or len(tot) != n_glob or per_rank * n_ranks != n_glob:
        return None
    order = sorted(range(n_glob), key=lambda e: (-tot[e], e))
    load = [0.0] * n_ranks; part = [[] for _ in range(n_ranks)]
    for e in order:
        r = min((r for r in range(n_ranks) if len(part[r]) < per_rank), key=lambda r: (load[r], r))
        part[r].append(e); load[r] += tot[e]
    return part


def _hot_order(L, glob_ids):
    """Local expert indices sorted hottest-first from a previous run's histogram (sum over rank files); None if unavailable."""
    d = os.environ.get('DSV4_KP_IQ_HOT_HIST')
    if not d:
        return None
    import glob as _g
    tot = None
    for f in _g.glob(os.path.join(d, 'hist-rank*.json')):
        h = json.load(open(f)).get(str(L))
        if h is not None:
            t = np.asarray(h, dtype=np.int64); tot = t if tot is None else tot + t
    if tot is None:
        return None
    c = tot[np.asarray(glob_ids)]
    return list(np.argsort(-c, kind='stable'))


def _place(t_cpu, dev):
    budget = float(os.environ.get('DSV4_KP_IQ_VRAM_GB', '14')) * (1 << 30)
    nb = t_cpu.numel()
    if _S['vram_bytes'] + nb <= budget:
        _S['vram_bytes'] += nb
        return t_cpu.to(dev), 'vram'
    from kp_v41_pinpool import host_like
    from vllm.utils.torch_utils import get_accelerator_view_from_cpu_tensor
    host = host_like(t_cpu)
    host.copy_(t_cpu)
    _S['host_bytes'] += nb
    v = get_accelerator_view_from_cpu_tensor(host)
    v._kp_host = host
    return v, 'host'


def install_method():
    from vllm.model_executor.layers.quantization import mxfp4 as M
    cls = M.Mxfp4MoEMethod
    orig_create, orig_pwal = cls.create_weights, cls.process_weights_after_loading

    def create_weights(self, layer, num_experts, hidden_size, intermediate_size_per_partition, params_dtype, **extra):
        L = _layer_idx(layer)
        if L is None or f'{L}.w1' not in _manifest():
            return orig_create(self, layer, num_experts, hidden_size, intermediate_size_per_partition, params_dtype, **extra)
        self._kp_iq_layer = L
        self.num_experts = num_experts
        self.intermediate_size = intermediate_size_per_partition
        self.hidden_size = hidden_size
        layer.params_dtype = params_dtype
        layer.num_experts = num_experts
        extra.pop('weight_loader', None)
        for n in ('w13_weight', 'w2_weight', 'w13_weight_scale', 'w2_weight_scale'):
            p = torch.nn.Parameter(torch.zeros(num_experts, 1, 1, dtype=torch.uint8), requires_grad=False)
            layer.register_parameter(n, p)

    def process_weights_after_loading(self, layer):
        L = getattr(self, '_kp_iq_layer', None)
        if L is None:
            return orig_pwal(self, layer)
        man = _manifest()
        em = getattr(layer, 'expert_map', None)
        n_glob = man[f'{L}.w1']['n_experts']
        if em is not None and os.environ.get('DSV4_KP_IQ_BALANCE') == '1':
            part = _balanced_partition(L, n_glob, int((em >= 0).sum()))
            if part is not None:
                newmap = torch.full_like(em, -1)
                mine = sorted(part[_rank()])
                for j, g in enumerate(mine):
                    newmap[g] = j
                em.copy_(newmap)                      # in place: the layer's _expert_map buffer used by apply()
        if em is None:
            glob_ids = list(range(n_glob))
        else:
            emc = em.cpu()
            glob_ids = [None] * int((emc >= 0).sum())
            for g in range(emc.numel()):
                if int(emc[g]) >= 0:
                    glob_ids[int(emc[g])] = g
        dev = layer.w13_weight.device
        info = {'K': man[f'{L}.w1']['in_features'], 'I': man[f'{L}.w1']['out_features'], 'layer': L, 'n_glob': n_glob}
        tiers = []
        order = _hot_order(L, glob_ids)
        H = int(os.environ.get('DSV4_KP_IQ_HOT_PER_LAYER', '0'))
        if order is not None and H > 0:
            H = min(H, len(glob_ids))
            hot_idx, cold_idx = sorted(order[:H]), sorted(order[H:])
            emap = torch.empty(len(glob_ids), dtype=torch.int32)
            for j, e in enumerate(hot_idx): emap[e] = j
            for j, e in enumerate(cold_idx): emap[e] = -1 - j
            info['emap'] = emap.to(dev)
            from kp_v41_pinpool import host_like
            from vllm.utils.torch_utils import get_accelerator_view_from_cpu_tensor
            for w in ('w1', 'w3', 'w2'):
                ent = man[f'{L}.{w}']
                full = _read_experts(ent, glob_ids)
                hot = full[hot_idx].contiguous().to(dev); _S['vram_bytes'] += hot.numel()
                if cold_idx:
                    hc = host_like(full[cold_idx]); hc.copy_(full[cold_idx]); _S['host_bytes'] += hc.numel()
                    cold = get_accelerator_view_from_cpu_tensor(hc); cold._kp_host = hc
                else:
                    cold = hot
                info[w] = (hot, ent['ggml_type_id'], ent['in_features'], cold)
                del full
            tiers = ['split %d/%d' % (H, len(glob_ids))]
        else:
            for w in ('w1', 'w3', 'w2'):
                ent = man[f'{L}.{w}']
                t, tier = _place(_read_experts(ent, glob_ids), dev)
                info[w] = (t, ent['ggml_type_id'], ent['in_features'])
                tiers.append(tier)
        ph13 = torch.zeros(len(glob_ids), 1, 1, dtype=torch.uint8, device=dev)
        ph2 = torch.zeros(len(glob_ids), 1, 1, dtype=torch.uint8, device=dev)
        ph13._kp_iq = info
        layer.w13_weight = torch.nn.Parameter(ph13, requires_grad=False)
        layer.w13_weight._kp_iq = info
        layer.w2_weight = torch.nn.Parameter(ph2, requires_grad=False)
        _S['layers'] += 1
        if _S['layers'] in (1, 40) or _S['layers'] % 10 == 0:
            _log('rank%d layer %d experts %d types %s tiers %s | vram %.1f GiB host %.1f GiB' % (
                _rank(), L, len(glob_ids), [man[f'{L}.{w}']['ggml_type'] for w in ('w1', 'w3', 'w2')], tiers,
                _S['vram_bytes'] / 2**30, _S['host_bytes'] / 2**30))
        self._build_moe_kernel(layer)

    cls.create_weights = create_weights
    cls.process_weights_after_loading = process_weights_after_loading
    _log('Mxfp4MoEMethod patched for IQ layers')


# ---------------- 4. experts apply ----------------

def _fast_flag(name):
    """Fast (non-exact) mode switches: DSV4_KP_FAST master, per-lever DSV4_KP_FAST_<NAME> overrides (default = master)."""
    v = os.environ.get('DSV4_KP_FAST_' + name)
    return (v if v is not None else os.environ.get('DSV4_KP_FAST', '0')) == '1'


def _parse_layers(spec):
    out = set()
    for part in (spec or '').split(','):
        part = part.strip()
        if not part:
            continue
        a, _, b = part.partition('-')
        out.update(range(int(a), int(b or a) + 1))
    return out


_FAST = {'exact_layers': None, 'checks': 0}


def _routing_prep(topk_ids, expert_map, E):
    if not hasattr(_routing_prep, 'loaded'):
        torch.ops.load_library(os.environ['DSV4_KP_IQ_ROUTE_LIB'])
        _routing_prep.loaded = True
        _log('fused stable decode routing ON (<=256 routes; unchanged GEMV math)')
    return torch.ops.kp_route.prep(topk_ids.contiguous(), expert_map, E)


def _graph_probe(info, tokens):
    from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphCapture as B
    from vllm.forward_context import get_forward_context, is_forward_context_available
    if not _S.get('probe_installed'):
        _S['probe_installed'] = True
        _S['probe_calls'] = 0
        _S['probe_replays'] = 0
        _S['probe_inside_replay'] = 0
        replay = B.replay

        def traced_replay(cap):
            before = _S['probe_calls']
            _S['probe_inside_replay'] += 1
            try:
                return replay(cap)
            finally:
                _S['probe_inside_replay'] -= 1
                _S['probe_replays'] += 1
                n = _S['probe_replays']
                if n in (1, 8, 32, 128, 512):
                    _log('GRAPH_PROBE replay #%d graphs=%d eager_breaks=%d IQ_captured_layers=%d IQ_host_calls=%d' % (
                        n, cap.num_graphs, cap.num_eager_breaks,
                        len(getattr(cap, '_kp_iq_capture_layers', set())), _S['probe_calls'] - before))
        B.replay = traced_replay
    _S['probe_calls'] += 1
    cap = B.current()
    if cap is not None and cap.capturing_segment:
        if not hasattr(cap, '_kp_iq_capture_layers'):
            cap._kp_iq_capture_layers = set()
        cap._kp_iq_capture_layers.add(info['layer'])
    stage = 'capture' if cap is not None and cap.capturing_segment else (
        'eager_during_replay' if _S['probe_inside_replay'] else 'eager_or_warmup')
    mode = str(get_forward_context().cudagraph_runtime_mode) if is_forward_context_available() else 'no_context'
    key = (info['layer'], tokens, stage, mode)
    seen = _S.setdefault('probe_seen', set())
    if key not in seen:
        seen.add(key)
        if info['layer'] in (0, 20, 39):
            _log('GRAPH_PROBE layer=%d tokens=%d stage=%s mode=%s' % (info['layer'], tokens, stage, mode))


def _fast_experts_on(layer):
    if not _fast_flag('EXPERTS_INT8'):
        return False
    if _FAST['exact_layers'] is None:
        _FAST['exact_layers'] = _parse_layers(os.environ.get('DSV4_KP_FAST_EXACT_LAYERS', ''))
        _log('FAST experts int8 ON (q8 block %s, exact layers %s)' % (os.environ.get('DSV4_KP_FAST_Q8_BLOCK', '32'), sorted(_FAST['exact_layers'])))
    return layer not in _FAST['exact_layers']

def _iq_forward(self, output, hidden_states, info, topk_weights, topk_ids, expert_map):
    from vllm.model_executor.layers.fused_moe.experts import rdna2_mxfp4_moe as R
    ops = _lib()
    T, topk = topk_ids.shape
    nR = T * topk
    w1, t1, K = info['w1'][:3]; w3, t3, _ = info['w3'][:3]; w2, t2, I = info['w2'][:3]
    emap = info.get('emap')
    E = emap.numel() if emap is not None else w1.size(0)
    if os.environ.get('DSV4_KP_IQ_HIST'):
        _hist_add(info['layer'], topk_ids.reshape(-1).long(), info.get('n_glob', 384))
    ids = topk_ids.reshape(-1)
    fused_route = os.environ.get('DSV4_KP_IQ_ROUTE') == '1' and nR <= 256
    if fused_route:
        order, tok_sorted, cnt, soff, grp_e, grp_b, grp_n = _routing_prep(topk_ids, expert_map, E)
    else:
        ids = ids.long()
        loc = expert_map[ids].long() if expert_map is not None else ids
        key = torch.where(loc >= 0, loc, torch.full_like(loc, E))
        order = torch.sort(key, stable=True).indices
        cnt = torch.zeros(E + 1, dtype=torch.int64, device=ids.device).scatter_add_(0, key, torch.ones_like(key))[:E]   # graph-safe (fixed size)
        soff = torch.zeros(E + 1, dtype=torch.int32, device=ids.device)
        soff[1:] = torch.cumsum(cnt, 0).to(torch.int32)
        tok_sorted = (order // topk).to(torch.int32)
    use_g = os.environ.get('DSV4_KP_IQ_GEMV', 'g') == 'g' and hasattr(ops, 'moe_gemv_g')
    if use_g:
        # compact groups of active experts, fixed size nR (graph-safe, no host sync): group id = rank of its expert among sorted keys
        if not fused_route:
            sk = key[order]
            start = torch.ones_like(sk, dtype=torch.bool); start[1:] = sk[1:] != sk[:-1]
            gid = torch.cumsum(start.to(torch.int64), 0) - 1
            pos = torch.arange(nR, device=ids.device, dtype=torch.int64)
            grp_e = torch.full((nR,), E, dtype=torch.int64, device=ids.device).scatter_(0, gid, sk).to(torch.int32)
            grp_b = torch.full((nR,), nR, dtype=torch.int64, device=ids.device).scatter_reduce_(0, gid, pos, 'amin').to(torch.int32)
            grp_n = torch.zeros((nR,), dtype=torch.int64, device=ids.device).scatter_reduce_(0, gid, pos + 1, 'amax').to(torch.int32)

        if os.environ.get('DSV4_KP_IQ_GROUP_CAP') == '1':
            # At most E local expert groups plus the remote-expert sentinel.
            # Keep the identical active groups; avoid launching over padded routes.
            groups = min(nR, E + 1)
            grp_e, grp_b, grp_n = grp_e[:groups], grp_b[:groups], grp_n[:groups]

        if emap is not None:
            cold_of = {id(info[w][0]): info[w][3] for w in ('w1', 'w3', 'w2')}
            mm = int(os.environ.get('DSV4_KP_IQ_PREFILL_MMAX', '64')) if nR >= 256 else 16   # more routes per weight pass in prefill (bitwise same)

            use_tile = nR >= 256 and os.environ.get('DSV4_KP_IQ_TILE', '0') == '1' and hasattr(ops, 'moe_gemm_h')
            bm = 16 if nR // max(1, emap.numel() * 4) >= 12 else 8      # routes per local expert ~ nR / (4 * E_local)

            def gemv(x_, w_, t_, k_, rt_, y_):
                if use_tile:   # prefill: tiled dequant-once GEMM (deterministic; not bitwise = GEMV order)
                    ops.moe_gemm_h(x_, w_, cold_of[id(w_)], emap, t_, k_, grp_e, grp_b, grp_n, rt_, y_, bm)
                elif mm >= 64 and hasattr(ops, 'moe_gemv_hs') and os.environ.get('DSV4_KP_IQ_HS', '1') == '1':
                    ops.moe_gemv_hs(x_, w_, cold_of[id(w_)], emap, t_, k_, grp_e, grp_b, grp_n, rt_, y_)   # bitwise = moe_gemv_h mmax 64
                else:
                    ops.moe_gemv_h(x_, w_, cold_of[id(w_)], emap, t_, k_, grp_e, grp_b, grp_n, rt_, y_, mm)
        else:
            def gemv(x_, w_, t_, k_, rt_, y_):
                ops.moe_gemv_g(x_, w_, t_, k_, grp_e, grp_b, grp_n, rt_, y_)
    else:
        def gemv(x_, w_, t_, k_, rt_, y_):
            ops.moe_gemv_e(x_, w_, t_, k_, soff, rt_, y_)
    pmin = int(os.environ.get('DSV4_KP_IQ_PREFILL_GEMM_MIN', '256'))
    if pmin > 0 and nR >= pmin and not torch.cuda.is_current_stream_capturing():
        # prefill: per active expert, dequantize its bytes to bf16 once (ggml-exact values) and run one GEMM over all its routes
        cnt_h = cnt.cpu().tolist(); soff_h = soff.cpu().tolist()
        em_h = info.get('emap_cpu')
        if em_h is None and emap is not None:
            em_h = info['emap_cpu'] = emap.cpu().tolist()

        def wbytes(w, e):
            if emap is None:
                return info[w][0][e]
            m = em_h[e]
            return info[w][0][m] if m >= 0 else info[w][3][-1 - m]

        def gemv(x_, w_, t_, k_, rt_, y_):
            wname = 'w1' if w_ is w1 else ('w3' if w_ is w3 else 'w2')
            rows_all = rt_.long()
            for e in range(E):
                if cnt_h[e] == 0:
                    continue
                a, b = soff_h[e], soff_h[e + 1]
                W = ops.dequant(wbytes(wname, e).contiguous(), t_, k_, 0)             # [N, K] bf16
                y_[a:b] = torch.mm(x_.index_select(0, rows_all[a:b]), W.t()).float()
    if use_g and emap is not None and pmin <= 0 or (use_g and emap is not None and nR < pmin):
        if _fast_experts_on(info['layer']) and hasattr(ops, 'moe_gemv_h8'):
            qb = int(os.environ.get('DSV4_KP_FAST_Q8_BLOCK', '32'))
            mm8 = 64 if nR >= 256 else 16
            qcache = {}

            def _q(x_):
                k = (x_.data_ptr(), x_.shape[1])
                if k not in qcache:
                    xq8 = torch.empty(x_.shape, dtype=torch.int8, device=x_.device)
                    xd8 = torch.empty(x_.shape[0], x_.shape[1] // qb, dtype=torch.float32, device=x_.device)
                    ops.quant_q8(x_, xq8, xd8, qb)
                    qcache[k] = (xq8, xd8)
                return qcache[k]
            exact_gemv = gemv

            def gemv(x_, w_, t_, k_, rt_, y_):
                a8, d8 = _q(x_)
                if mm8 >= 64 and qb == 32 and hasattr(ops, 'moe_gemv_h8s') and os.environ.get('DSV4_KP_FAST_H8S', '1') == '1':
                    ops.moe_gemv_h8s(a8, d8, w_, cold_of[id(w_)], emap, t_, k_, grp_e, grp_b, grp_n, rt_, y_)   # LDS-staged prefill
                else:
                    ops.moe_gemv_h8(a8, d8, w_, cold_of[id(w_)], emap, t_, k_, grp_e, grp_b, grp_n, rt_, y_, mm8, qb)
                if _FAST['checks'] < int(os.environ.get('DSV4_KP_FAST_CHECK', '6')) and not torch.cuda.is_current_stream_capturing():
                    _FAST['checks'] += 1
                    ref = torch.zeros_like(y_); exact_gemv(x_, w_, t_, k_, rt_, ref)
                    err = ((y_ - ref).norm() / ref.norm().clamp_min(1e-12)).item()
                    _log('FAST int8 check #%d layer %d rows %d rel_err %.3e' % (_FAST['checks'], info['layer'], y_.shape[0], err))
    xq = _qdq(R, hidden_states).to(torch.bfloat16).contiguous()
    gs = torch.zeros(nR, w1.size(1), dtype=torch.float32, device=ids.device)
    us = torch.zeros(nR, w3.size(1), dtype=torch.float32, device=ids.device)
    gemv(xq, w1, t1, K, tok_sorted, gs)
    gemv(xq, w3, t3, K, tok_sorted, us)
    gate = gs.to(torch.bfloat16).float(); up = us.to(torch.bfloat16).float()
    limit = getattr(self.quant_config, 'gemm1_clamp_limit', None)
    if limit is not None:
        gate = gate.clamp(max=float(limit)); up = up.clamp(min=-float(limit), max=float(limit))
    act = torch.nn.functional.silu(gate) * up
    act *= topk_weights.reshape(-1)[order].reshape(-1, 1).float()
    dq = _qdq(R, act.to(torch.bfloat16)).to(torch.bfloat16).contiguous()
    ds = torch.zeros(nR, w2.size(1), dtype=torch.float32, device=ids.device)
    ar = torch.arange(nR, dtype=torch.int32, device=ids.device)      # down input row j = sorted route j
    gemv(dq, w2, t2, I, ar, ds)
    down = torch.zeros_like(ds)
    down[order] = ds                                                    # unique indices -> deterministic scatter
    out = down.to(torch.bfloat16).float().view(T, topk, -1).sum(dim=1)
    output.copy_(out.to(output.dtype))



def _draft_ref_apply(self, R, output, hidden_states, w1, w2, topk_weights, topk_ids, activation, global_num_experts, expert_map):
    """vllm 0.34 non-IQ (DSpark draft, MXFP4) MoE with the checkpoint reference's semantics, as the 0.31 fork's FP8_DOT path:
    UE8M0-scaled E4M3 activation Q/DQ before both GEMMs, no fp16 atomic top-k reduction (per-(token,k) rows, then a
    fixed-order fp32 weighted sum) -> deterministic. Upstream 0.34 casts bf16->fp16 and reduces top-k with fp16 atomics."""
    from vllm import _custom_ops as ops
    from vllm.model_executor.layers.fused_moe.moe_align_block_size import moe_align_block_size
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    x = _qdq(R, hidden_states).to(torch.float16)
    local = w1.shape[0]
    topk = topk_ids.size(1); M = x.size(0)
    bsm = R._block_size_m(M)
    sti, eids, ntp = moe_align_block_size(topk_ids, bsm, local, expert_map, ignore_invalid_experts=True)
    w13s = getattr(self, 'w13_weight_scale', None); w2s = getattr(self, 'w2_weight_scale', None)
    empty = torch.empty(0, device=x.device)
    w1_out = torch.zeros(M * topk, w1.shape[2], dtype=torch.float16, device=x.device)
    ops.moe_mxfp4_gemm_rdna2(x, w1_out, w1, w13s, empty, sti, eids, ntp, topk, bsm, False, 0)
    act = R._swiglu_split(w1_out, getattr(self.quant_config, 'gemm1_clamp_limit', None)) if activation == MoEActivation.SILU else w1_out
    act = _qdq(R, act.to(torch.bfloat16)).to(torch.float16).contiguous()
    y = torch.zeros(M * topk, w2.shape[2], dtype=torch.float16, device=x.device)
    ops.moe_mxfp4_gemm_rdna2(act, y, w2, w2s, empty, sti, eids, ntp, 1, bsm, False, 0)
    out = (y.view(M, topk, -1).float() * topk_weights.float().view(M, topk, 1)).sum(1)
    output.copy_(out.to(output.dtype))

def install_apply():
    from vllm.model_executor.layers.fused_moe.experts import rdna2_mxfp4_moe as R
    cls = R.RDNA2Mxfp4MoEExperts
    orig = cls.apply

    def apply(self, output, hidden_states, w1, w2, topk_weights, topk_ids, activation, global_num_experts, expert_map,
              a1q_scale, a2_scale, workspace13, workspace2, expert_tokens_meta, apply_router_weight_on_input):
        info = getattr(w1, '_kp_iq', None)
        if info is None and os.environ.get('DSV4_KP_DRAFT_MOE_REF', '0') == '1' and not apply_router_weight_on_input:
            _S['draft_ref'] = _S.get('draft_ref', 0) + 1
            if _S['draft_ref'] == 1:
                _log('non-IQ MoE (draft) -> reference-semantics path (fp8 qdq, no fp16 atomics)')
            return _draft_ref_apply(self, R, output, hidden_states, w1, w2, topk_weights, topk_ids, activation, global_num_experts, expert_map)
        if info is None:
            return orig(self, output, hidden_states, w1, w2, topk_weights, topk_ids, activation, global_num_experts, expert_map,
                        a1q_scale, a2_scale, workspace13, workspace2, expert_tokens_meta, apply_router_weight_on_input)
        if os.environ.get('DSV4_KP_IQ_GRAPH_PROBE') == '1':
            _graph_probe(info, hidden_states.shape[0])
        _tm = os.environ.get('DSV4_KP_IQ_TIME') == '1' and not torch.cuda.is_current_stream_capturing()
        if _tm:
            _e0 = torch.cuda.Event(enable_timing=True); _e1 = torch.cuda.Event(enable_timing=True); _e0.record()
        _iq_forward(self, output, hidden_states, info, topk_weights, topk_ids, expert_map)
        if _tm:
            _e1.record(); _e1.synchronize()
            b = 'prefill' if hidden_states.shape[0] >= 64 else 'decode'
            st = _S.setdefault('time_' + b, [0, 0.0, 0])
            st[0] += 1; st[1] += _e0.elapsed_time(_e1); st[2] += hidden_states.shape[0]
            if st[0] % 80 == 0:
                _log('IQ_TIME %s: %d calls, %.2f ms/call, %.1f tokens/call, %.3f ms/token-layer' % (b, st[0], st[1] / st[0], st[2] / st[0], st[1] / max(st[2], 1)))
        _S['calls'] += 1
        if os.environ.get('DSV4_KP_IQ_HIST') and _S['calls'] % 160 == 0 and not torch.cuda.is_current_stream_capturing():
            _hist_dump()
        n = int(os.environ.get('DSV4_KP_IQ_SELFCHECK', '0'))
        if _S['checks'] < n and not torch.cuda.is_current_stream_capturing():
            _S['checks'] += 1
            _selfcheck(self, output, hidden_states, info, topk_weights, topk_ids, expert_map)
    cls.apply = apply
    _log('RDNA2Mxfp4MoEExperts.apply patched (IQ path for layers carrying _kp_iq)')


def _selfcheck(self, output, hidden_states, info, topk_weights, topk_ids, expert_map):
    """fp64 reference of the same math (dequant via kp_iq.dequant = ggml-exact values); logs relative error."""
    from vllm.model_executor.layers.fused_moe.experts import rdna2_mxfp4_moe as R
    ops = _lib()
    emap = info.get('emap')

    def ex(w, e):
        if emap is None:
            return info[w][0][e]
        m = int(emap[e]); return info[w][0][m] if m >= 0 else info[w][3][-1 - m]
    t1, K = info['w1'][1], info['w1'][2]; t3 = info['w3'][1]; t2, I = info['w2'][1], info['w2'][2]
    T, topk = topk_ids.shape
    xq = _qdq(R, hidden_states).to(torch.bfloat16).double()
    ref = torch.zeros(T, hidden_states.size(1), dtype=torch.float64, device=hidden_states.device)
    for t in range(T):
        for k in range(topk):
            g = int(topk_ids[t, k]); e = int(expert_map[g]) if expert_map is not None else g
            if e < 0:
                continue
            W1 = ops.dequant(ex('w1', e).contiguous(), t1, K, 1).double(); W3 = ops.dequant(ex('w3', e).contiguous(), t3, K, 1).double()
            W2 = ops.dequant(ex('w2', e).contiguous(), t2, I, 1).double()
            a = torch.nn.functional.silu(W1 @ xq[t]) * (W3 @ xq[t]) * float(topk_weights[t, k])
            ref[t] += W2 @ a
    err = float((output.double() - ref).norm() / ref.norm().clamp_min(1e-30))
    _log('rank%d selfcheck #%d layer %d T=%d rel_err %.3e (vs fp64 without bf16/fp8 boundaries; expect ~1e-2)' % (
        _rank(), _S['checks'], info['layer'], T, err))


def install():
    install_iterator_filter()
    install_method()
    install_apply()
