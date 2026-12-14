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



def h5_types():
    """ggml types the h5/h5b decode kernels cover: IQ2_* always; + IQ3_XXS, IQ3_S, Q3_K, MXFP4 with kp_iq >= k24 (DSV4_KP_IQ_H5_EXT=1)."""
    return (16, 17, 22, 18, 21, 11, 39) if os.environ.get('DSV4_KP_IQ_H5_EXT') == '1' else (16, 17, 22)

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

def _iq_bf16_qdq(R, x):
    if (os.environ.get('DSV4_KP_IQ_FUSED_QDQ') == '1' and x.is_cuda
            and x.dtype == torch.bfloat16 and x.is_contiguous() and x.shape[-1] % 128 == 0):
        from kp_v41_iq_qdq import round_blocks
        return round_blocks(x)
    return _qdq(R, x).to(torch.bfloat16).contiguous()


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


def _read_expert_rows_into(ent, ids, dest):
    """Stream selected expert bytes into their final CPU storage."""
    _, rows, width = ent['shape']
    stride = rows * width
    target = memoryview(dest.numpy()).cast('B')
    if len(target) != len(ids) * stride:
        raise ValueError('invalid expert destination size')
    with open(ent['file'], 'rb', buffering=0) as shard:
        for i, expert in enumerate(ids):
            shard.seek(ent['data_offset'] + expert * stride)
            view = target[i * stride:(i + 1) * stride]
            while view:
                n = shard.readinto(view)
                if not n:
                    raise EOFError('short IQ expert shard')
                view = view[n:]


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
            C = min(int(os.environ.get('DSV4_KP_IQ_LRU', '0')), H) if os.environ.get('DSV4_KP_IQ_STREAM_LOAD') == '1' else 0
            if C > 0:
                # decode cold-expert cache: the last C hot slots are LRU-managed (kp_v41_iqcache); host pool = LRU-initial + cold
                static, lru0 = sorted(order[:H - C]), list(order[H - C:H])
                hot_idx = static + lru0
                cold_idx = lru0 + sorted(order[H:])
            else:
                hot_idx, cold_idx = sorted(order[:H]), sorted(order[H:])
            emap = torch.empty(len(glob_ids), dtype=torch.int32)
            for j, e in enumerate(cold_idx): emap[e] = -1 - j
            for j, e in enumerate(hot_idx): emap[e] = j
            R_early = int(os.environ.get('DSV4_KP_IQ_EARLY', '0') or 0) if C > 0 else 0
            if R_early > 0:
                # kp_v41_early: the last R LRU slots become staging slots for next-layer prefetch; their initial owners go back
                # to the host pool (they are already in it: cold_idx = lru0 + rest, so host index j = position in lru0)
                R_early = min(R_early, C - 1)
                for j in range(C - R_early, C):
                    emap[lru0[j]] = -1 - j
                info['early'] = {'R': R_early, 'base': H - R_early}
            if C > 0 and os.environ.get('DSV4_KP_IQ_LRU_FAST', '1') == '1':
                # one contiguous [layers, n_local] emap pool and [layers, n_local+1] touch pool -> one H2D / D2H / zero per step
                nl = int(os.environ.get('DSV4_KP_IQ_N_LAYERS', '40'))
                if 'emap_pool' not in _S:
                    _S['emap_pool'] = torch.zeros(nl, len(glob_ids), dtype=torch.int32, device=dev)
                    _S['touch_pool'] = torch.zeros(nl, len(glob_ids) + 1, dtype=torch.int32, device=dev)
                    _S['pool_rows'] = 0
                row = _S['pool_rows']; _S['pool_rows'] += 1
                _S['emap_pool'][row].copy_(emap.to(dev))
                info['emap'] = _S['emap_pool'][row]
                info['_pool_row'] = row
            else:
                info['emap'] = emap.to(dev)
            if C > 0:
                info['lru'] = {'C': C - R_early, 'base': H - C, 'slot_owner': list(lru0[:C - R_early]), 'host_idx': {e: j for j, e in enumerate(cold_idx)},
                               'mirror': emap.tolist(), 'touch': (_S['touch_pool'][info['_pool_row']] if '_pool_row' in info
                                                                  else torch.zeros(len(glob_ids) + 1, dtype=torch.int32, device=dev)),
                               'n_local': len(glob_ids)}
                _S.setdefault('lru_infos', {})[L] = info
            from kp_v41_pinpool import host_like
            from vllm.utils.torch_utils import get_accelerator_view_from_cpu_tensor
            for w in ('w1', 'w3', 'w2'):
                ent = man[f'{L}.{w}']
                if os.environ.get('DSV4_KP_IQ_STREAM_LOAD') == '1':
                    shape = tuple(ent['shape'][1:])
                    staging = torch.empty((len(hot_idx), *shape), dtype=torch.uint8)
                    _read_expert_rows_into(ent, [glob_ids[e] for e in hot_idx], staging)
                    hot = staging.to(dev)
                    del staging
                    _S['vram_bytes'] += hot.numel()
                    cold = hot
                    if cold_idx:
                        template = torch.empty((len(cold_idx), *shape), device='meta', dtype=torch.uint8)
                        if os.environ.get('DSV4_KP_IQ_BAL') == '1':
                            import kp_v41_epool
                            hc = kp_v41_epool.host_like_shared(template, L, w)
                        else:
                            hc = host_like(template)
                        _read_expert_rows_into(ent, [glob_ids[e] for e in cold_idx], hc)
                        _S['host_bytes'] += hc.numel()
                        cold = get_accelerator_view_from_cpu_tensor(hc)
                        cold._kp_host = hc
                    info[w] = (hot, ent['ggml_type_id'], ent['in_features'], cold)
                else:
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
            _S.setdefault('cold_infos', {})[L] = info
            if os.environ.get('DSV4_KP_IQ_BAL') == '1' and os.environ.get('DSV4_KP_IQ_STREAM_LOAD') == '1':
                import kp_v41_epool
                kp_v41_epool.record_layer(L, glob_ids, cold_idx, static if C > 0 else hot_idx,
                                          int(os.environ.get('DSV4_KP_IQ_N_LAYERS', '40')))
                info['glob_ids'] = list(glob_ids)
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
    from collections import Counter
    from functools import partial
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
                    callbacks = Counter(
                        f'{segment.func.__module__}.{segment.func.__qualname__}'
                        for segment in cap.segments if isinstance(segment, partial)
                        and hasattr(segment.func, '__qualname__')
                    )
                    _log('GRAPH_PROBE replay #%d eager callbacks=%s' % (n, dict(callbacks)))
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


_PF = {'slots': None, 'stream': None, 'ready': {}, 'turn': 0, 'n': 0, 'matrix_slot': None}


def _pf_bytes(info):
    return sum(info[w][3]._kp_host.numel() for w in ('w1', 'w3', 'w2') if getattr(info[w][3], '_kp_host', None) is not None)


def _matrix_capacity():
    matrix_sizes = (
        cold._kp_host.numel()
        for info in _S['cold_infos'].values()
        for weight in ('w1', 'w3', 'w2')
        if (cold := info[weight][3]) is not None and hasattr(cold, '_kp_host')
    )
    return max(matrix_sizes, default=0)


def _copy_cold_matrix(cold, slot):
    host = getattr(cold, '_kp_host', None)
    if host is None:
        return cold
    staged = slot[:host.numel()].view(host.shape)
    staged.copy_(host, non_blocking=True)
    return staged


def _stage_cold_matrix(cold):
    """Stage one weight matrix on the current stream before its expert kernel."""
    host = getattr(cold, '_kp_host', None)
    if host is None:
        return cold
    slot = _PF['matrix_slot']
    if slot is None:
        capacity = _matrix_capacity()
        slot = torch.empty(capacity, dtype=host.dtype, device=cold.device)
        _PF['matrix_slot'] = slot
        _log('PREFETCH matrix on: one VRAM slot x %.2f GiB' % (capacity / 2**30))
    # The previous matrix kernel and the next copy use the same stream.
    return _copy_cold_matrix(cold, slot)


def _start_matrix_pipeline(info):
    """Overlap projection copies while retaining the existing GEMV order."""
    weights = [info[name] for name in ('w1', 'w3', 'w2')]
    state = _PF.get('matrix_pipeline')
    if state is None:
        device = weights[0][0].device
        capacity = _matrix_capacity()
        stream = torch.cuda.Stream(device=device)
        slots = [torch.empty(capacity, dtype=torch.uint8, device=device) for _ in range(2)]
        state = _PF['matrix_pipeline'] = stream, slots
        _log('PREFETCH matrix pipeline on: two VRAM slots x %.2f GiB' % (capacity / 2**30))
    stream, slots = state
    current = torch.cuda.current_stream()
    stream.wait_stream(current)
    ready = []

    def stage(index):
        with torch.cuda.stream(stream):
            view = _copy_cold_matrix(weights[index][3], slots[index % 2])
            done = torch.cuda.Event()
            done.record(stream)
        ready.append((view, done))

    stage(0)
    stage(1)
    indices = {id(weight[0]): index for index, weight in enumerate(weights)}

    def for_weight(weight):
        index = indices[id(weight)]
        view, done = ready[index]
        current.wait_event(done)
        if index == 1:
            # The main stream has consumed W1. Reuse its slot for W2
            # while the W3 kernel runs from the other slot.
            stream.wait_stream(current)
            stage(2)
        return view

    return for_weight


def _pf_copy(info, slot, stream):
    """Copy layer `info`'s cold expert bytes (pinned host) into VRAM slot `slot` on `stream`; returns {w: staged tensor}."""
    buf = _PF['slots'][slot]; off = 0; views = {}
    with torch.cuda.stream(stream):
        for w in ('w1', 'w3', 'w2'):
            c = info[w][3]; h = getattr(c, '_kp_host', None)
            if h is None:
                views[w] = c; continue
            v = buf[off:off + h.numel()].view(h.shape); off += h.numel()
            v.copy_(h, non_blocking=True)
            views[w] = v
    return views


def _prefetch_cold(info):
    """Exact prefill lever (DSV4_KP_IQ_PREFETCH=1): DMA this layer's cold experts into a VRAM slot (double-buffered, next layer
    prefetched on a side stream while this layer computes) so the GEMV reads VRAM instead of host memory over PCIe. Same bytes,
    same kernels -> bitwise identical results. Eager prefill only."""
    infos = _S.get('cold_infos') or {}
    if _PF['slots'] is None:
        mx = max(_pf_bytes(i) for i in infos.values())
        dev = info['w1'][0].device
        _PF['slots'] = [torch.empty(mx, dtype=torch.uint8, device=dev) for _ in range(2)]
        _PF['stream'] = torch.cuda.Stream(device=dev)
        _log('PREFETCH on: 2 VRAM slots x %.2f GiB (layers %d)' % (mx / 2**30, len(infos)))
    L = info['layer']; cur = torch.cuda.current_stream()
    got = _PF['ready'].pop(L, None)
    if got is not None:
        ev, slot, views = got
        cur.wait_event(ev)
    else:   # not prefetched: copy now on the current stream (still DMA, no overlap)
        slot = _PF['turn']; _PF['turn'] ^= 1
        _PF['ready'] = {}          # any in-flight prefetch may target this slot; drop it (it was never consumed)
        views = _pf_copy(info, slot, cur)
    nxt = infos.get(L + 1)
    if nxt is not None:
        other = slot ^ 1
        _PF['ready'].pop(L + 1, None)
        mark = torch.cuda.Event(); mark.record(cur)       # everything already queued (previous layer's use of `other`) precedes the copy
        _PF['stream'].wait_event(mark)
        nviews = _pf_copy(nxt, other, _PF['stream'])
        done = torch.cuda.Event(); done.record(_PF['stream'])
        _PF['ready'][L + 1] = (done, other, nviews)
        _PF['turn'] = slot          # next unprefetched copy goes to the slot this layer frees last
    _PF['n'] += 1
    return {id(info[w][0]): views[w] for w in ('w1', 'w3', 'w2')}

def _iq_forward(self, output, hidden_states, info, topk_weights, topk_ids, expert_map,
                *, route_override=None, group_cap_override=None, return_routes=False, xq_pre=None):
    from vllm.model_executor.layers.fused_moe.experts import rdna2_mxfp4_moe as R
    ops = _lib()
    release_temps = os.environ.get('DSV4_KP_IQ_RELEASE_TEMPS') == '1'
    T, topk = topk_ids.shape
    nR = T * topk
    if (os.environ.get('DSV4_KP_IQ_DECSPLIT') == '1' and not _S.get('ds_ref') and not _S.get('ds_in_check') and nR <= 256 and route_override is None
            and not return_routes and _S.get('ds_checks', 0) < int(os.environ.get('DSV4_KP_DECSPLIT_CHECK', '0'))
            and not torch.cuda.is_current_stream_capturing()):
        # DECSPLIT eager bitwise self-check (every rank runs the same calls -> collectives stay matched)
        import kp_v41_decsplit as DS
        _S['ds_checks'] = _S.get('ds_checks', 0) + 1
        ref = torch.empty_like(output)
        _S['ds_ref'] = True
        try:
            _iq_forward(self, ref, hidden_states, info, topk_weights, topk_ids, expert_map, xq_pre=xq_pre)
        finally:
            _S['ds_ref'] = False
        _S['ds_in_check'] = True
        try:
            _iq_forward(self, output, hidden_states, info, topk_weights, topk_ids, expert_map, xq_pre=xq_pre)
        finally:
            _S['ds_in_check'] = False
        ok = torch.equal(ref.contiguous().view(torch.int16), output.contiguous().view(torch.int16))
        nsp = _S.pop('ds_last_split', -1)
        _log('rank%d decsplit check #%d layer %d T=%d split %s -> %s' % (_rank(), _S['ds_checks'], info['layer'], T, nsp,
                                                                     'BITWISE' if ok else 'MISMATCH'))
        if not ok:
            raise RuntimeError('decsplit: split partial != unsplit reference')
        return
    expert_map0 = expert_map
    w1, t1, K = info['w1'][:3]; w3, t3, _ = info['w3'][:3]; w2, t2, I = info['w2'][:3]
    emap = info.get('emap')
    E = emap.numel() if emap is not None else w1.size(0)
    if os.environ.get('DSV4_KP_IQ_HIST'):
        _hist_add(info['layer'], topk_ids.reshape(-1).long(), info.get('n_glob', 384))
    ids = topk_ids.reshape(-1)
    lru = info.get('lru')
    # ROUTE2 (r3 lib, 2026-12-03): kp_route.prep2 also does the LRU touch, sorted routing weights and the down-GEMV row map
    # in the same single-block kernel (integer/copy ops only -> exact by construction; eager self-check below).
    _r2 = (os.environ.get('DSV4_KP_IQ_ROUTE2') == '1' and nR <= 256 and not return_routes and route_override is None
           and os.environ.get('DSV4_KP_IQ_ROUTE') == '1' and expert_map is not None and expert_map.dtype == torch.int32
           and os.environ.get('DSV4_KP_IQ_DECBAL') != '1' and os.environ.get('DSV4_KP_IQ_DECBAL2') != '1'
           and (lru is None or (emap is not None and lru['n_local'] == E)) and not _S.get('r2_off'))
    if lru is not None and nR <= 256 and not _r2:
        _loc = expert_map[ids.long()] if expert_map is not None else ids.long()
        lru['touch'].index_fill_(0, torch.where(_loc >= 0, _loc, torch.full_like(_loc, lru['n_local'])).long(), 1)
    decbal = None
    if os.environ.get('DSV4_KP_IQ_DECBAL') == '1' and not torch.cuda.is_current_stream_capturing() and emap is not None:
        import kp_v41_decbal
        kp_v41_decbal.build_all(topk_ids.device)      # first eager call (profile prefill): all layers, before any capture
    if (os.environ.get('DSV4_KP_IQ_DECBAL') == '1' and nR <= 256 and emap is not None and info.get('lru') is not None
            and route_override is None and not return_routes and os.environ.get('DSV4_KP_IQ_H5') == '1'
            and all(info[w][1] in (16, 17, 22) for w in ('w1', 'w3', 'w2'))):     # h5b covers the IQ2 types only (IQ3_XXS layers stay unbalanced)
        import kp_v41_decbal
        expert_map, emap, E, _db_bases, _db_nc = kp_v41_decbal.plan(info, topk_ids, emap)
        decbal = {id(info[w][0]): _db_bases[w] for w in ('w1', 'w3', 'w2')}
    db2 = None
    if os.environ.get('DSV4_KP_IQ_DECBAL2') == '1' and emap is not None:
        import kp_v41_decbal2 as D2
        if not D2._capturing():
            D2.build_all(topk_ids.device)             # first eager call (profile run): all layers, before any capture
        if (decbal is None and nR <= 256 and info.get('lru') is not None and route_override is None and not return_routes
                and os.environ.get('DSV4_KP_IQ_H5') == '1' and D2.eligible(info) and not _S.get('db2_ref')):
            if not release_temps or os.environ.get('DSV4_KP_IQ_FUSED_COMBINE') == '1' or os.environ.get('DSV4_KP_IQ_ROUTE') != '1':
                raise RuntimeError('decbal2 needs IQ_RELEASE_TEMPS=1, IQ_ROUTE=1 and FUSED_COMBINE off (its combine path)')
            db2 = D2.plan(info, topk_ids, emap)
            expert_map, emap, E = db2['em_ext'], db2['emap_ext'], db2['E_ext']
            decbal = {id(info[w][0]): db2['bases'][w] for w in ('w1', 'w3', 'w2')}
            _db_nc = db2['Nc']
    route_on = os.environ.get('DSV4_KP_IQ_ROUTE') == '1' if route_override is None else route_override
    fused_route = route_on and nR <= 256
    wsort_r2 = ar_r2 = inv_r2 = None
    if fused_route and _r2:
        if not hasattr(_routing_prep, 'loaded'):
            torch.ops.load_library(os.environ['DSV4_KP_IQ_ROUTE_LIB']); _routing_prep.loaded = True
        chk = _S.get('r2_checks', 0) < int(os.environ.get('DSV4_KP_IQ_ROUTE2_CHECK', '8')) and not torch.cuda.is_current_stream_capturing()
        t_before = lru['touch'].clone() if (chk and lru is not None) else None
        _p2 = torch.ops.kp_route.prep2(
            topk_ids.contiguous(), expert_map, E, topk_weights.contiguous(), lru['touch'] if lru is not None else None)
        (order, tok_sorted, cnt, soff, grp_e, grp_b, grp_n, wsort_r2, ar_r2) = _p2[:9]
        inv_r2 = _p2[9] if len(_p2) > 9 else None
        if chk:
            _S['r2_checks'] = _S.get('r2_checks', 0) + 1
            ref = torch.ops.kp_route.prep(topk_ids.contiguous(), expert_map, E)
            parts = {n: torch.equal(a, b) for n, a, b in zip(('order', 'tok', 'cnt', 'soff', 'ge', 'gb', 'gn'),
                                                              (order, tok_sorted, cnt, soff, grp_e, grp_b, grp_n), ref)}
            w_ref = topk_weights.reshape(-1)[ref[0]].float()
            # bitwise, NaN-aware (the profile run's dummy routing weights can be NaN; torch.equal(NaN, NaN) is False)
            parts['wsort'] = bool(torch.equal(torch.isnan(wsort_r2), torch.isnan(w_ref))
                                  and torch.equal(wsort_r2.nan_to_num(0.0).view(torch.int32), w_ref.nan_to_num(0.0).view(torch.int32)))
            parts['ar'] = torch.equal(ar_r2, torch.arange(nR, dtype=torch.int32, device=ids.device))
            if t_before is not None:
                _l = expert_map[ids.long()]
                # the LRU cache zeroes/copies the touch row on its own stream between steps, so compare only what this call
                # must have set (every touched slot == 1), not the whole row (12-03 FT7: whole-row compare raced)
                _k = torch.where(_l >= 0, _l, torch.full_like(_l, lru['n_local'])).long()
                torch.cuda.synchronize()
                parts['touch'] = bool((lru['touch'][_k] == 1).all())
            # touch only steers LRU cache recency (which experts stay in VRAM), never the math: report, don't fail on it
            if not parts.get('touch', True):
                _k2 = torch.where(_l >= 0, _l, torch.full_like(_l, lru['n_local'])).long()
                _log('route2 touch note rank%d: E=%d n_local=%d keys=%s touch_at_keys=%s' % (
                    _rank(), E, lru['n_local'], _k2.tolist()[:24], lru['touch'][_k2].tolist()[:24]))
                parts.pop('touch')
            ok = all(parts.values())
            _log('route2 check #%d T=%d -> %s%s' % (_S['r2_checks'], T, 'EXACT' if ok else 'MISMATCH ',
                                                   '' if ok else str({k: v for k, v in parts.items() if not v})))
            if not ok:
                raise RuntimeError('kp_route.prep2 differs from prep + torch side work')
    elif fused_route:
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

        cap_on = os.environ.get('DSV4_KP_IQ_GROUP_CAP') == '1' if group_cap_override is None else group_cap_override
        if cap_on:
            # At most E local expert groups plus the remote-expert sentinel.
            # Keep the identical active groups; avoid launching over padded routes.
            groups = min(nR, E + 1)
            grp_e, grp_b, grp_n = grp_e[:groups], grp_b[:groups], grp_n[:groups]

        if emap is not None:
            cold_of = {id(info[w][0]): info[w][3] for w in ('w1', 'w3', 'w2')}
            prefetch = os.environ.get('DSV4_KP_IQ_PREFETCH')
            if os.environ.get('DSV4_KP_IQ_PREFETCH_PIPELINE') == '1':
                prefetch = 'pipeline'
            elif os.environ.get('DSV4_KP_IQ_PREFETCH_MATRIX') == '1':
                prefetch = 'matrix'
            if prefetch in ('1', 'matrix', 'pipeline') and not (
                nR >= int(os.environ.get('DSV4_KP_IQ_PREFETCH_MIN', '12288' if prefetch == 'pipeline' else '256'))
                and not torch.cuda.is_current_stream_capturing()
                and (_S.get('cold_infos') or {}).get(info['layer']) is info
            ):
                prefetch = None
            if prefetch in ('matrix', 'pipeline'):
                stream = torch.cuda.current_stream()
                if stream != _PF.setdefault('matrix_stream', stream):
                    prefetch = None
            if prefetch == '1':
                cold_of = _prefetch_cold(info)
            pipelined_matrix = None
            mm = int(os.environ.get('DSV4_KP_IQ_PREFILL_MMAX', '64')) if nR >= 256 else int(os.environ.get('DSV4_KP_IQ_DECODE_MMAX', '16'))

            use_tile = nR >= 256 and os.environ.get('DSV4_KP_IQ_TILE', '0') == '1' and hasattr(ops, 'moe_gemm_h')
            bm = 16 if nR // max(1, emap.numel() * 4) >= 12 else 8      # routes per local expert ~ nR / (4 * E_local)
            fastq = {}      # per-forward int8 activation cache (w1/w3 share x)

            def gemv(x_, w_, t_, k_, rt_, y_):
                nonlocal pipelined_matrix
                if use_tile:   # prefill: tiled dequant-once GEMM (deterministic; not bitwise = GEMV order)
                    ops.moe_gemm_h(x_, w_, cold_of[id(w_)], emap, t_, k_, grp_e, grp_b, grp_n, rt_, y_, bm)
                elif mm >= 64 and os.environ.get('DSV4_KP_IQ_HS3') == '1' and hasattr(ops, 'moe_gemv_hs3'):
                    # register-blocked (2 rows/warp, 16-route tiles): bitwise = moe_gemv_hs (G10 microbench 2.2-3.5x)
                    # VRAM experts: 16-route tiles (weights re-read per tile, cheap from VRAM); host experts: 64-route tiles
                    # (one PCIe read of the weights per 64 routes, as moe_gemv_hs). Disjoint outputs, same per-output order.
                    nr3, mm3 = int(os.environ.get('DSV4_KP_IQ_HS3_NR', '2')), int(os.environ.get('DSV4_KP_IQ_HS3_MM', '16'))
                    cold = cold_of[id(w_)]
                    if prefetch == 'matrix':
                        cold = _stage_cold_matrix(cold)
                    elif prefetch == 'pipeline':
                        if pipelined_matrix is None:
                            pipelined_matrix = _start_matrix_pipeline(info)
                        cold = pipelined_matrix(w_)
                    if prefetch in ('1', 'matrix', 'pipeline'):
                        ops.moe_gemv_hs3(x_, w_, cold, emap, t_, k_, grp_e, grp_b, grp_n, rt_, y_, nr3, mm3, 0)
                    else:
                        ops.moe_gemv_hs3(x_, w_, cold, emap, t_, k_, grp_e, grp_b, grp_n, rt_, y_, nr3, mm3, 1)
                        host_tile = int(os.environ.get('DSV4_KP_IQ_HS3_HOST_MM', '64'))
                        host_rows = int(os.environ.get('DSV4_KP_IQ_HS3_HOST_NR', '1'))
                        store = (True,) if os.environ.get('DSV4_KP_IQ_HS3_UNROLL_STORE') == '1' else ()
                        ops.moe_gemv_hs3(x_, w_, cold, emap, t_, k_, grp_e, grp_b, grp_n, rt_, y_, host_rows, host_tile, 2, *store)
                elif mm >= 64 and hasattr(ops, 'moe_gemv_hs') and os.environ.get('DSV4_KP_IQ_HS', '1') == '1':
                    ops.moe_gemv_hs(x_, w_, cold_of[id(w_)], emap, t_, k_, grp_e, grp_b, grp_n, rt_, y_)   # bitwise = moe_gemv_h mmax 64
                elif decbal is not None and mm < 64:
                    # decode balancing: own + borrowed experts in one launch; cold slots address each rank's host pool
                    ops.moe_gemv_h5b(x_, w_, decbal[id(w_)], _db_nc, emap, t_, k_, grp_e, grp_b, grp_n, rt_, y_, 2, 8)
                elif (mm < 64 and os.environ.get('DSV4_KP_FAST_COLD_INT8') == '1' and hasattr(ops, 'moe_gemv_h8')
                      and hasattr(ops, 'moe_gemv_h5') and t_ in (16, 17, 22) and x_.dtype == torch.bfloat16 and x_.shape[1] % 32 == 0):
                    # FAST MODE (not exact): VRAM experts on the exact LDS-table kernel, host-RAM experts on the int8 (q8_1-style
                    # activations, ~0.5% rel err) kernel, which reads the PCIe-bound cold weights ~1.4x faster (G14b).
                    Ec = emap.numel()
                    cold_g = (emap[grp_e.clamp(max=Ec - 1).long()] < 0) & (grp_e < Ec)
                    sent = torch.full_like(grp_e, Ec)
                    ops.moe_gemv_h5(x_, w_, cold_of[id(w_)], emap, t_, k_, torch.where(cold_g, sent, grp_e), grp_b, grp_n, rt_, y_, 2, 8)
                    kq = (x_.data_ptr(), x_.shape[0], x_.shape[1])
                    if fastq.get('k') != kq:
                        xq8 = torch.empty(x_.shape, dtype=torch.int8, device=x_.device)
                        xd8 = torch.empty(x_.shape[0], x_.shape[1] // 32, dtype=torch.float32, device=x_.device)
                        ops.quant_q8(x_, xq8, xd8, 32)
                        fastq.update(k=kq, q=(xq8, xd8))
                    xq8, xd8 = fastq['q']
                    ops.moe_gemv_h8(xq8, xd8, w_, cold_of[id(w_)], emap, t_, k_, torch.where(cold_g, grp_e, sent), grp_b, grp_n, rt_, y_, 16, 32)
                elif mm < 64 and os.environ.get('DSV4_KP_IQ_H5') == '1' and hasattr(ops, 'moe_gemv_h5') and t_ in h5_types():
                    # LDS grid tables + 2 rows/warp, MMAX 8: bitwise = moe_gemv_h (G8 microbench 1.3x on VRAM experts)
                    _gy = int(os.environ.get('DSV4_KP_IQ_H5_GY', '0') or 0)
                    if (_gy > 0 and hasattr(ops, 'moe_gemv_h5g') and t_ in (16, 17, 22) and x_.dtype == torch.bfloat16
                            and not _S.get('h5g_off')):
                        # H5_GY (12-12): grid y = gy blocks looping over group slots (no dispatch of empty slots); same math/order
                        ops.moe_gemv_h5g(x_, w_, cold_of[id(w_)], emap, t_, k_, grp_e, grp_b, grp_n, rt_, y_, 2, 8, _gy)
                        if _S.get('h5g_checks', 0) < int(os.environ.get('DSV4_KP_IQ_H5_GY_CHECK', '16')) and not torch.cuda.is_current_stream_capturing():
                            _S['h5g_checks'] = _S.get('h5g_checks', 0) + 1
                            ref = y_.clone()
                            ops.moe_gemv_h5(x_, w_, cold_of[id(w_)], emap, t_, k_, grp_e, grp_b, grp_n, rt_, ref, 2, 8)
                            ok = torch.equal(ref.view(torch.int32), y_.view(torch.int32))
                            _log('h5g check #%d gy %d rows %d groups %d -> %s' % (_S['h5g_checks'], _gy, y_.shape[0], grp_e.numel(), 'BITWISE' if ok else 'MISMATCH (disabled)'))
                            if not ok:
                                _S['h5g_off'] = True; y_.copy_(ref)
                    else:
                        ops.moe_gemv_h5(x_, w_, cold_of[id(w_)], emap, t_, k_, grp_e, grp_b, grp_n, rt_, y_, 2, 8)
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
    xq = _iq_bf16_qdq(R, hidden_states) if xq_pre is None else xq_pre
    nrow = int(soff[E]) if return_routes else nR       # local routes are the sorted prefix; the kernels skip the sentinel group
    dsp = None
    if (os.environ.get('DSV4_KP_IQ_DECSPLIT') == '1' and nR <= 256 and _S.get('ds_diag', 0) < 6
            and not torch.cuda.is_current_stream_capturing()):
        _S['ds_diag'] = _S.get('ds_diag', 0) + 1
        import kp_v41_decsplit as DS
        _log('rank%d decsplit diag layer %s T=%d: ref %s r2 %s fused %s use_g %s emap %s decbal %s db2 %s mm %s H5 %s FACT %s fast %s types %s elig %s' % (
            _rank(), info.get('layer'), T, _S.get('ds_ref'), _r2, fused_route, use_g, emap is not None, decbal is not None,
            db2 is not None, (mm if emap is not None and use_g else None), os.environ.get('DSV4_KP_IQ_H5'),
            os.environ.get('DSV4_KP_IQ_FUSED_ACT'), _fast_experts_on(info['layer']), [info[w][1] for w in ('w1', 'w3', 'w2')],
            (DS.eligible(info), info.get('lru') is not None, '_pool_row' in info, tuple(info['w1'][3].shape), tuple(info['w2'][3].shape))))
    if (os.environ.get('DSV4_KP_IQ_DECSPLIT') == '1' and not _S.get('ds_ref') and _r2 and fused_route and use_g
            and emap is not None and decbal is None and db2 is None and nR <= 256 and not return_routes and mm < 64
            and os.environ.get('DSV4_KP_IQ_H5') == '1' and os.environ.get('DSV4_KP_IQ_FUSED_ACT') == '1'
            and os.environ.get('DSV4_KP_FAST_COLD_INT8') != '1' and not _fast_experts_on(info['layer'])
            and all(info[w][1] in h5_types() for w in ('w1', 'w3', 'w2'))):
        import kp_v41_decsplit as DS
        if DS.eligible(info):
            dsp = DS.plan(info, topk_ids, topk_weights, soff, grp_e, E, nrow)
            if dsp is not None:
                grp_e = dsp['grp_e']          # owner skips its split experts (the gemv closure reads grp_e at call time)
                if _S.get('ds_in_check'):
                    torch.cuda.synchronize()
                    _S['ds_last_split'] = int((dsp['ge'] < dsp['S']).sum())
    compact_down = (
        return_routes and os.environ.get('DSV4_KP_IQ_COMPACT_DOWN') == '1'
        and use_g and emap is not None and mm >= 64 and not use_tile and hasattr(ops, 'moe_gemv_hs3')
        and os.environ.get('DSV4_KP_IQ_HS3') == '1' and (pmin <= 0 or nR < pmin)
        and not _fast_experts_on(info['layer'])
        and int(os.environ.get('DSV4_KP_IQ_HS3_NR', '2')) == 2
        and int(os.environ.get('DSV4_KP_IQ_HS3_MM', '16')) == 16
        and int(os.environ.get('DSV4_KP_IQ_HS3_HOST_NR', '1')) == 1
        and int(os.environ.get('DSV4_KP_IQ_HS3_HOST_MM', '64')) == 64
    )
    compact_up = (
        compact_down and os.environ.get('DSV4_KP_IQ_COMPACT_UP') == '1'
        and os.environ.get('DSV4_KP_IQ_FUSED_ACT') == '1' and hasattr(ops, 'moe_act')
        and os.environ.get('DSV4_KP_IQ_ACT_ROUND') != '1'
    )
    # moe_act rounds gate and up projections to BF16 before applying SiLU.
    up_dtype = torch.bfloat16 if compact_up else torch.float32
    if compact_up and nrow and not _S.get('compact_up_logged'):
        _S['compact_up_logged'] = True
        _log('rank%d compact BF16 gate and up output active' % _rank())
    # DSV4_KP_IQ_NOZERO_UP=1 (2026-12-11, kernel trim): gate/up outputs are written only for local routes (the sorted prefix
    # [0, soff[E])); rows past it flow elementwise into dq rows the down GEMV never reads (it walks the same local groups),
    # so the two zero fills per layer are dead work. Self-checks below compare the local prefix only in this mode.
    nozero = os.environ.get('DSV4_KP_IQ_NOZERO_UP') == '1'
    alloc = torch.empty if nozero else torch.zeros
    if dsp is not None and not torch.cuda.is_current_stream_capturing():
        alloc = torch.zeros            # eager: skipped split rows stay finite for the act self-checks
    gs = alloc(nrow, w1.size(1), dtype=up_dtype, device=ids.device)
    us = alloc(nrow, w3.size(1), dtype=up_dtype, device=ids.device)
    gemv(xq, w1, t1, K, tok_sorted, gs)
    gemv(xq, w3, t3, K, tok_sorted, us)
    dsp_dq = DS.phase_a(xq, info, dsp, getattr(self.quant_config, 'gemm1_clamp_limit', None)) if dsp is not None else None
    _ar_ok = (os.environ.get('DSV4_KP_IQ_ACT_ROUND') == '1' and os.environ.get('DSV4_KP_IQ_FUSED_QDQ') == '1'
              and hasattr(ops, 'moe_act_round') and gs.dim() == 2 and gs.shape[1] % 128 == 0
              and not _S.get('act_round_off'))
    if _ar_ok and os.environ.get('DSV4_KP_IQ_FUSED_ACT') == '1' and _S.get('act_checks', 0) >= int(os.environ.get('DSV4_KP_IQ_FUSED_ACT_CHECK', '8')):
        # ACT_ROUND (k25, 2026-12-04): moe_act + round_blocks in one launch; bitwise == the two-kernel path (eager self-check)
        limit = getattr(self.quant_config, 'gemm1_clamp_limit', None)
        wsort = wsort_r2 if wsort_r2 is not None else topk_weights.reshape(-1)[order[:nrow]].float().contiguous()
        lim_f, has_l = (float(limit), 1) if limit is not None else (0.0, 0)
        dq = ops.moe_act_round(gs, us, wsort, lim_f, has_l)
        if _S.get('ar_checks', 0) < int(os.environ.get('DSV4_KP_IQ_ACT_ROUND_CHECK', '8')) and not torch.cuda.is_current_stream_capturing():
            _S['ar_checks'] = _S.get('ar_checks', 0) + 1
            ref = _iq_bf16_qdq(R, ops.moe_act(gs, us, wsort, lim_f, has_l))
            # rows past the local routes are never read by the down GEMV; compare all rows (garbage-free: gs/us are zeroed)
            nl = int(soff[E]) if nozero else ref.shape[0]
            ok = torch.equal(ref[:nl].view(torch.int16), dq[:nl].view(torch.int16))
            _log('act_round check #%d rows %d -> %s' % (_S['ar_checks'], nrow, 'BITWISE' if ok else 'MISMATCH (disabled)'))
            if not ok:
                _S['act_round_off'] = True
                dq = ref
        del gs, us
    elif os.environ.get('DSV4_KP_IQ_FUSED_ACT') == '1' and hasattr(ops, 'moe_act'):
        limit = getattr(self.quant_config, 'gemm1_clamp_limit', None)
        wsort = wsort_r2 if wsort_r2 is not None else topk_weights.reshape(-1)[order[:nrow]].float().contiguous()
        a16 = ops.moe_act(gs, us, wsort, float(limit) if limit is not None else 0.0, 1 if limit is not None else 0)
        if _S.get('act_checks', 0) < int(os.environ.get('DSV4_KP_IQ_FUSED_ACT_CHECK', '8')) and not torch.cuda.is_current_stream_capturing():
            _S['act_checks'] = _S.get('act_checks', 0) + 1
            g_ = gs.to(torch.bfloat16).float(); u_ = us.to(torch.bfloat16).float()
            if limit is not None:
                g_ = g_.clamp(max=float(limit)); u_ = u_.clamp(min=-float(limit), max=float(limit))
            r_ = torch.nn.functional.silu(g_) * u_
            r_ *= topk_weights.reshape(-1)[order[:nrow]].reshape(-1, 1).float()
            nl = int(soff[E]) if nozero else r_.shape[0]
            ok = torch.equal(r_[:nl].to(torch.bfloat16).view(torch.int16), a16[:nl].view(torch.int16))
            _log('fused act check #%d rows %d -> %s' % (_S['act_checks'], nrow, 'BITWISE' if ok else 'MISMATCH'))
            if not ok:
                raise RuntimeError('kp_iq.moe_act differs from the torch path')
        del gs, us
        dq = _iq_bf16_qdq(R, a16)
        del a16
    else:
        dq = None
    if dq is None:
      gate = gs.to(torch.bfloat16).float()
      if release_temps:
        del gs
      up = us.to(torch.bfloat16).float()
      if release_temps:
          del us
      limit = getattr(self.quant_config, 'gemm1_clamp_limit', None)
      if limit is not None:
          gate = gate.clamp(max=float(limit)); up = up.clamp(min=-float(limit), max=float(limit))
      act = torch.nn.functional.silu(gate) * up
      if release_temps:
          del gate, up
      act *= topk_weights.reshape(-1)[order[:nrow]].reshape(-1, 1).float()
      dq = _iq_bf16_qdq(R, act.to(torch.bfloat16))
      if release_temps:
          del act
    # Gathered route output was rounded to BF16 immediately after the down projection.
    down_dtype = torch.bfloat16 if compact_down else torch.float32
    if compact_down and nrow and not _S.get('compact_down_logged'):
        _S['compact_down_logged'] = True
        _log('rank%d compact BF16 down output active' % _rank())
    ds = torch.zeros(nrow, w2.size(1), dtype=down_dtype, device=ids.device)
    ar = ar_r2 if ar_r2 is not None else torch.arange(nR, dtype=torch.int32, device=ids.device)      # down input row j = sorted route j
    gemv(dq, w2, t2, I, ar, ds)
    if dsp is not None:
        DS.phase_b(dsp_dq, info, dsp, ds)            # owner: exchanged split rows -> its f32 route rows
        del dsp_dq
    if return_routes:
        return ds.to(torch.bfloat16), order[:nrow]
    if (not fused_route and os.environ.get('DSV4_KP_IQ_XCHG') == '1' and nR >= int(os.environ.get('DSV4_KP_IQ_XCHG_MIN', '256'))
            and not torch.cuda.is_current_stream_capturing()):
        # exact assignment-invariant combine (kp_v41_xchg): local routes are the sorted prefix [0, soff[E])
        import kp_v41_xchg
        n_loc = int(soff[E])
        full = kp_v41_xchg.gather_routes(ds[:n_loc].to(torch.bfloat16), order[:n_loc], nR, ds.shape[1])
        del ds, dq
        out = full.float().view(T, topk, -1).sum(dim=1)
        if _rank() == 0:
            output.copy_(out.to(output.dtype))
        else:
            output.zero_()
        _S['xchg'] = _S.get('xchg', 0) + 1
        if _S['xchg'] in (1, 100, 1000):
            _log('rank%d xchg combine #%d rows %d local %d' % (_rank(), _S['xchg'], nR, n_loc))
        return
    if (release_temps and os.environ.get('DSV4_KP_IQ_FUSED_COMBINE') == '1' and hasattr(ops, 'moe_combine')
            and _S.get('comb_mode', 0) >= 0 and ds.is_contiguous()):
        del dq
        inv = torch.empty_like(order); inv[order] = torch.arange(nR, device=order.device, dtype=order.dtype)
        mode = _S.get('comb_mode', 0)
        o16 = ops.moe_combine(ds, inv, T, topk, mode)
        if _S.get('comb_checks', 0) < int(os.environ.get('DSV4_KP_IQ_FUSED_COMBINE_CHECK', '8')) and not torch.cuda.is_current_stream_capturing():
            _S['comb_checks'] = _S.get('comb_checks', 0) + 1
            d_ = torch.empty_like(ds, dtype=torch.bfloat16); d_[order] = ds.to(torch.bfloat16)
            ref = d_.float().view(T, topk, -1).sum(dim=1).to(output.dtype)
            ok = torch.equal(ref.view(torch.int16), o16.view(torch.int16))
            if not ok and mode == 0:
                o1 = ops.moe_combine(ds, inv, T, topk, 1)
                if torch.equal(ref.view(torch.int16), o1.view(torch.int16)):
                    _S['comb_mode'] = 1; o16 = o1; ok = True
            _log('fused combine check #%d T=%d mode %d -> %s' % (_S['comb_checks'], T, _S.get('comb_mode', 0), 'BITWISE' if ok else 'MISMATCH (disabled)'))
            if not ok:
                _S['comb_mode'] = -1; o16 = ref
        del ds
        output.copy_(o16)
        return
    if (release_temps and inv_r2 is not None and db2 is None and os.environ.get('DSV4_KP_IQ_COMBINE2') == '1'
            and output.dtype == torch.bfloat16 and output.dim() == 2 and output.stride(1) == 1 and ds.is_contiguous()
            and _combine2_ok(T, topk, ds.shape[1], ds.device)):
        del dq
        torch.ops.kp_route.combine(ds, inv_r2, T, topk, output)     # = scatter + bf16 round + torch-order top-k sum + cast
        return
    if release_temps:
        del dq
        # Rounding commutes with this permutation; every destination is written.
        down = torch.empty_like(ds, dtype=torch.bfloat16)
        down[order] = ds.to(torch.bfloat16)
        del ds
        if db2 is not None:
            D2.exchange(down, db2)                     # -> this rank's reference route rows (returned rows in, borrowed rows out)
        out = down.float().view(T, topk, -1).sum(dim=1)
        if db2 is not None and _S.get('db2_checks', 0) < int(os.environ.get('DSV4_KP_DECBAL2_CHECK', '0')) and not D2._capturing():
            # bitwise self-check against the unbalanced reference forward on the same inputs (eager calls only)
            _S['db2_checks'] = _S.get('db2_checks', 0) + 1
            ref = torch.empty_like(output)
            _S['db2_ref'] = True
            try:
                _iq_forward(self, ref, hidden_states, info, topk_weights, topk_ids, expert_map0, xq_pre=xq)
            finally:
                _S['db2_ref'] = False
            got = out.to(output.dtype)
            ok = torch.equal(got.contiguous().view(torch.int16), ref.contiguous().view(torch.int16))
            nmv = int((db2['src'] >= 0).sum())
            _log('rank%d decbal2 check #%d layer %d T=%d borrowed-rows %d -> %s' % (_rank(), _S['db2_checks'], info['layer'], T, nmv,
                                                                                     'BITWISE' if ok else 'MISMATCH'))
            if not ok:
                raise RuntimeError('decbal2: balanced partial != unbalanced reference')
    else:
        down = torch.zeros_like(ds)
        down[order] = ds                                                # unique indices -> deterministic scatter
        out = down.to(torch.bfloat16).float().view(T, topk, -1).sum(dim=1)
    output.copy_(out.to(output.dtype))



def _combine2_ok(T, topk, H, dev):
    """kp_route.combine is used only for (T, topk, H) shapes proven bitwise == the torch combine on random data. All decode
    shapes (T <= 256 // topk) are tested once per process, at the first eager call, before CUDA-graph capture."""
    tab = _S.get('comb2_tab')
    if tab is None:
        if torch.cuda.is_current_stream_capturing():
            return False
        tab = _S['comb2_tab'] = {}
        g = torch.Generator(device=dev).manual_seed(20261204)
        bad = []
        for t in range(1, 256 // topk + 1):
            ok = True
            for trial in range(4):
                R = t * topk
                ds = torch.randn(R, H, generator=g, device=dev) * (10.0 ** (trial - 1))
                order = torch.randperm(R, device=dev)
                inv = torch.empty_like(order); inv[order] = torch.arange(R, device=dev)
                down = torch.empty(R, H, dtype=torch.bfloat16, device=dev); down[order] = ds.to(torch.bfloat16)
                ref = down.float().view(t, topk, -1).sum(dim=1).to(torch.bfloat16)
                out = torch.empty(t, H, dtype=torch.bfloat16, device=dev)
                torch.ops.kp_route.combine(ds, inv, t, topk, out)
                ok = ok and torch.equal(ref.view(torch.int16), out.view(torch.int16))
            tab[(t, topk, H)] = ok
            if not ok:
                bad.append(t)
        _log('combine2 self-test topk=%d H=%d: T 1..%d bitwise ok except %s' % (topk, H, 256 // topk, bad or 'none'))
    return tab.get((T, topk, H), False)

_BAL = {'tables': {}, 'calls': 0, 'moved': 0, 'spread0': 0.0, 'spread1': 0.0}


def _bal_tables(L, dev):
    """Per layer, from all ranks' manifests: owner[g], movable[g] (host copy on its owner), per-rank global->local maps."""
    t = _BAL['tables'].get(L)
    if t is not None:
        return t
    import kp_v41_epool
    n_glob = None
    owner, movable, g2l, hostpos = {}, set(), [], []
    for r in range(4):
        m = kp_v41_epool.manifest(r)['layers'][str(L)]
        mp = {g: j for j, g in enumerate(m['all_glob'])}
        g2l.append(mp)
        hostpos.append({g: j for j, g in enumerate(m['cold_glob'])})
        st = set(m['static_glob'])
        for g in m['all_glob']:
            owner[g] = r
            if g not in st and g in hostpos[r]:
                movable.add(g)
    n_glob = max(owner) + 1
    own = [owner[g] for g in range(n_glob)]
    import numpy as np
    t = {'owner': own, 'movable': [g in movable for g in range(n_glob)], 'g2l': g2l, 'hostpos': hostpos, 'n_glob': n_glob, 'em': {}}
    t['own_np'] = np.asarray(own, dtype=np.int64); t['mov_np'] = np.asarray(t['movable'], dtype=bool)
    t['g2l_np'] = [np.asarray([g2l[r].get(g, -1) for g in range(n_glob)], dtype=np.int64) for r in range(4)]
    _BAL['tables'][L] = t
    return t


def _bal_assign(t, cnt):
    """Deterministic greedy (numpy): start from static owners; move the movable expert with the largest cost < gap from the
    most to the least loaded rank while that lowers the maximum. cost = routes + B (B = host weight read, route units).
    Identical on every rank (same inputs, same tie-breaks: lowest rank / lowest expert id)."""
    import numpy as np
    B = float(os.environ.get('DSV4_KP_IQ_BAL_B', '12'))
    own, mov = t['own_np'], t['mov_np']
    cnt = np.asarray(cnt, dtype=np.float64)
    asg = own.copy()
    cost = np.where(cnt > 0, cnt + np.where(mov, B, 0.0), 0.0)
    load = np.bincount(own, weights=cost, minlength=4)
    l0 = load.copy()
    cand = mov & (cnt > 0)
    w = cnt + B
    for _ in range(int(os.environ.get('DSV4_KP_IQ_BAL_MOVES', '64'))):
        hi = int(np.argmax(load)); lo = int(np.argmin(load))
        gap = load[hi] - load[lo]
        ok = cand & (asg == hi) & (w < gap)
        if not ok.any():
            break
        g = int(np.argmax(np.where(ok, w, -1.0)))
        asg[g] = lo; load[hi] -= w[g]; load[lo] += w[g]
    return asg, l0, load


def _iq_forward_bal(self, output, hidden_states, info, topk_weights, topk_ids, expert_map):
    """Prefill: dynamically balanced expert assignment over all ranks' movable experts + exact route exchange."""
    import numpy as np
    import kp_v41_epool, kp_v41_xchg
    L = info['layer']; dev = topk_ids.device
    t = _bal_tables(L, dev)
    me = _rank()
    T, topk = topk_ids.shape; nR = T * topk
    cnt = torch.bincount(topk_ids.reshape(-1).long(), minlength=t['n_glob']).cpu().numpy()
    asg, l0, l1 = _bal_assign(t, cnt)
    own = t['own_np']
    rows, idxs = [], []
    xq = None
    for p in range(4):
        mine = (asg == me) & (own == p)
        if p != me and not (mine & (cnt > 0)).any():
            continue
        em = np.where(mine, t['g2l_np'][p], -1).astype(np.int32)
        if p == me:
            info_p = info
        else:
            key = (L, p)
            info_p = t['em'].get(key)
            if info_p is None:
                pe = torch.empty(len(t['g2l'][p]), dtype=torch.int32).fill_(-(1 << 30))
                for g, j in t['g2l'][p].items():
                    if g in t['hostpos'][p]:
                        pe[j] = -1 - t['hostpos'][p][g]
                info_p = dict(info)
                info_p['emap'] = pe.to(dev)
                for w in ('w1', 'w3', 'w2'):
                    hot, ty, K, _c = info[w]
                    info_p[w] = (hot, ty, K, kp_v41_epool.peer_cold(p, L, w))
                info_p.pop('lru', None)
                t['em'][key] = info_p
        if xq is None:
            from vllm.model_executor.layers.fused_moe.experts import rdna2_mxfp4_moe as R
            xq = _iq_bf16_qdq(R, hidden_states)
        r_, i_ = _iq_forward(self, None, hidden_states, info_p, topk_weights, topk_ids, torch.from_numpy(em).to(dev),
                             return_routes=True, xq_pre=xq)
        rows.append(r_); idxs.append(i_)
    S_ = int(os.environ.get('DSV4_KP_SLICE_ROWS', '0') or 0)
    sliced_exchange = S_ > 0 and T > S_ and os.environ.get('DSV4_KP_XCHG_SLICED') == '1'
    if S_ > 0 and T > S_:
        # Release the per-owner buffers before exchange allocates its output.
        # With no borrowed experts, publish the existing contiguous rows.
        send_rows = rows[0] if len(rows) == 1 else torch.cat(rows)
        send_idx = idxs[0] if len(idxs) == 1 else torch.cat(idxs)
        del rows, idxs, r_, i_
        if sliced_exchange:
            kp_v41_xchg.combine_token_slices(send_rows, send_idx, output, topk, S_)
        else:
            root_only = os.environ.get('DSV4_KP_XCHG_ROOT_ONLY') == '1'
            full = kp_v41_xchg.gather_routes(send_rows, send_idx, nR, send_rows.shape[1], root_only=root_only)
        del send_rows, send_idx
    else:
        full = kp_v41_xchg.gather_routes(torch.cat(rows), torch.cat(idxs), nR, rows[0].shape[1])
        del rows, idxs
    if me != 0:
        output.zero_()
    elif not sliced_exchange and S_ > 0 and T > S_:
        # superchunk: combine on S-token slices (prod's step shape -> same bits; bounds the fp32 temp to S x topk x H)
        fv = full.view(T, topk, -1)
        for a in range(0, T, S_):
            output[a:a + S_].copy_(fv[a:a + S_].float().sum(dim=1).to(output.dtype))
    elif not sliced_exchange:
        out = full.float().view(T, topk, -1).sum(dim=1)
        output.copy_(out.to(output.dtype))
    _BAL['calls'] += 1; _BAL['moved'] += int(((asg != own) & (cnt > 0)).sum())
    m0 = l0.sum() / 4; _BAL['spread0'] += l0.max() / max(m0, 1e-9); _BAL['spread1'] += l1.max() / max(m0, 1e-9)
    if _BAL['calls'] in (1, 10) or _BAL['calls'] % 200 == 0:
        k = _BAL['calls']
        _log('rank%d bal #%d: moved/call %.1f, max/mean load static %.3f -> balanced %.3f' % (
            me, k, _BAL['moved'] / k, _BAL['spread0'] / k, _BAL['spread1'] / k))


def _compare_iq_paths(self, output, hidden_states, info, weights, ids, expert_map):
    """Diagnostic only: compare old/old/new on the same real inputs, retain old output.

The external marker is enabled only after uninstrumented reference repeats.
No collectives run here. Never execute comparisons inside captured graphs.
"""
    marker = os.environ.get('DSV4_KP_IQ_COMPARE_MARKER')
    if not marker or not os.path.exists(marker):
        return
    from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphCapture as B
    from vllm.forward_context import get_forward_context, is_forward_context_available
    if B.current() is not None or not is_forward_context_available():
        return
    ctx = get_forward_context()
    if getattr(ctx, 'attn_metadata', None) is None:
        return
    padding = getattr(ctx, 'is_padding', None)
    if torch.is_tensor(padding) and bool(padding.all().item()):
        return
    phase = 'prefill' if hidden_states.shape[0] >= 64 else 'small'
    key = (info['layer'], phase)
    seen = _S.setdefault('compare_seen', set())
    if key in seen:
        return
    # Synchronization is intentional in this diagnostic, never enabled in speed runs.
    # Compute into separate buffers before writing output: output may alias input.
    first = torch.empty_like(output)
    repeated = torch.empty_like(output)
    candidate = torch.empty_like(output)
    _iq_forward(self, first, hidden_states, info, weights, ids, expert_map,
                route_override=False, group_cap_override=False)
    _iq_forward(self, repeated, hidden_states, info, weights, ids, expert_map,
                route_override=False, group_cap_override=False)
    _iq_forward(self, candidate, hidden_states, info, weights, ids, expert_map,
                route_override=True, group_cap_override=True)
    if not bool(torch.isfinite(first).all().item()):
        _log('IQ_COMPARE skip nonfinite layer=%d phase=%s' % (info['layer'], phase))
        return
    seen.add(key)
    repeat_ok = torch.equal(first.contiguous().view(torch.uint8), repeated.contiguous().view(torch.uint8))
    candidate_ok = torch.equal(repeated.contiguous().view(torch.uint8), candidate.contiguous().view(torch.uint8))
    _log('IQ_COMPARE rank%d layer=%d phase=%s tokens=%d old_repeat=%s old_vs_new=%s' % (
        _rank(), info['layer'], phase, hidden_states.shape[0], repeat_ok, candidate_ok))
    if not repeat_ok or not candidate_ok:
        from pathlib import Path
        path = Path(marker).parent / ('iq-mismatch-r%d-L%d-%s.pt' % (_rank(), info['layer'], phase))
        torch.save(dict(layer=info['layer'], phase=phase, hidden_states=hidden_states.cpu(),
                        topk_weights=weights.cpu(), topk_ids=ids.cpu(), first=first.cpu(),
                        repeated=repeated.cpu(), candidate=candidate.cpu()), path)
        raise RuntimeError('IQ_COMPARE local bitwise mismatch; inputs and outputs saved to ' + str(path))
    output.copy_(first)
    return True



def _draft_ref_apply(self, R, output, hidden_states, w1, w2, topk_weights, topk_ids, activation, global_num_experts, expert_map):
    """vllm 0.34 non-IQ (DSpark draft, MXFP4) MoE with the checkpoint reference's semantics, as the 0.31 fork's FP8_DOT path:
    UE8M0-scaled E4M3 activation Q/DQ before both GEMMs, no fp16 atomic top-k reduction (per-(token,k) rows, then a
    fixed-order fp32 weighted sum) -> deterministic. Upstream 0.34 casts bf16->fp16 and reduces top-k with fp16 atomics."""
    from vllm import _custom_ops as ops
    from vllm.model_executor.layers.fused_moe.moe_align_block_size import moe_align_block_size
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    x = _qdq(R, hidden_states).to(torch.float16)
    local = w1.shape[0]
    if os.environ.get('DSV4_KP_DRAFT_EMAP_LOG') == '1' and _S.get('emap_logged', 0) < 2 and not torch.cuda.is_current_stream_capturing():
        _S['emap_logged'] = _S.get('emap_logged', 0) + 1
        em = expert_map.tolist() if expert_map is not None else None
        valid = [i for i, v in enumerate(em) if v >= 0] if em is not None else None
        ids = topk_ids.flatten().tolist()
        nloc = sum(1 for i in ids if em is not None and 0 <= i < len(em) and em[i] >= 0)
        _log('rank%d draft MoE: w1 %s, global_num_experts %s, expert_map len %s valid %s..%s (%s), routes %d of which local %d, ids %s' % (
            _rank(), tuple(w1.shape), global_num_experts, None if em is None else len(em), valid[0] if valid else None, valid[-1] if valid else None,
            None if valid is None else len(valid), len(ids), nloc, ids[:12]))
    topk = topk_ids.size(1); M = x.size(0)
    bsm = R._block_size_m(M)
    # moe_align_block_size needs the GLOBAL expert count when an expert_map is given (it maps global -> local and drops
    # non-local routes). Passing the local count (as upstream RDNA2Mxfp4MoEExperts.apply does) drops every route whose
    # global id >= local count, i.e. ALL routes on EP ranks 1-3 -> the draft MoE only ever used rank 0's experts 0-31
    # (live introspection 2026-11-28). DSV4_KP_DRAFT_ALIGN_GLOBAL=1 passes the global count.
    n_align = global_num_experts if (expert_map is not None and os.environ.get('DSV4_KP_DRAFT_ALIGN_GLOBAL', '0') == '1') else local
    sti, eids, ntp = moe_align_block_size(topk_ids, bsm, n_align, expert_map, ignore_invalid_experts=True)
    w13s = getattr(self, 'w13_weight_scale', None); w2s = getattr(self, 'w2_weight_scale', None)
    empty = torch.empty(0, device=x.device)
    w1_out = torch.zeros(M * topk, w1.shape[2], dtype=torch.float16, device=x.device)
    ops.moe_mxfp4_gemm_rdna2(x, w1_out, w1, w13s, empty, sti, eids, ntp, topk, bsm, False, 0)
    act = R._swiglu_split(w1_out, getattr(self.quant_config, 'gemm1_clamp_limit', None)) if activation == MoEActivation.SILU else w1_out
    act = _qdq(R, act.to(torch.bfloat16)).to(torch.float16).contiguous()
    y = torch.zeros(M * topk, w2.shape[2], dtype=torch.float16, device=x.device)
    ops.moe_mxfp4_gemm_rdna2(act, y, w2, w2s, empty, sti, eids, ntp, 1, bsm, False, 0)
    out = (y.view(M, topk, -1).float() * topk_weights.float().view(M, topk, 1)).sum(1)
    if expert_map is not None and os.environ.get('DSV4_KP_DRAFT_EP_REDUCE', '0') == '1':
        # The DSpark draft runs replicated (dense TP=1) but its routed experts are expert-parallel (32 of 128 per rank):
        # nothing sums the ranks' partial routed outputs, so each rank drafted with only its own quarter of the experts
        # (live probe 2026-11-28: vLLM drafter == rank-local-experts-only reference at cos 0.999). Sum them here
        # (kp_gred ordered all-reduce via the hooked TP all-reduce; TP group == EP group == 4 ranks).
        # NB the drafter forward runs under a patched TP group of size 1 (draft TP=1), so tensor_model_parallel_all_reduce
        # is a no-op there (EPR1 2026-11-28: acceptance unchanged). Reduce on the REAL 4-rank TP group (cached from the
        # target's MoE calls), temporarily restoring it so the kp_gred ordered reduce (not RCCL) is used.
        from vllm.distributed import parallel_state as ps
        cur = ps.get_tp_group()
        real = _S.get('real_tp')
        if real is None or real.world_size != 4:
            raise RuntimeError('draft EP reduce: real TP group unknown (cur world %d)' % cur.world_size)
        saved = ps._TP
        ps._TP = real
        try:
            out = real.all_reduce(out.contiguous())
        finally:
            ps._TP = saved
        if _S.get('draft_ep_logged') is None:
            _S['draft_ep_logged'] = 1
            _log('draft MoE: EP partials summed on the real TP group (drafter-time TP world %d, real %d)' % (cur.world_size, real.world_size))
    output.copy_(out.to(output.dtype))

def install_apply():
    from vllm.model_executor.layers.fused_moe.experts import rdna2_mxfp4_moe as R
    cls = R.RDNA2Mxfp4MoEExperts
    orig = cls.apply

    def apply(self, output, hidden_states, w1, w2, topk_weights, topk_ids, activation, global_num_experts, expert_map,
              a1q_scale, a2_scale, workspace13, workspace2, expert_tokens_meta, apply_router_weight_on_input):
        info = getattr(w1, '_kp_iq', None)
        if info is not None and _S.get('real_tp') is None:
            from vllm.distributed import parallel_state as _ps
            _S['real_tp'] = _ps.get_tp_group()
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
        if (os.environ.get('DSV4_KP_IQ_RECORD_DECODE') == '1' and hidden_states.shape[0] <= 16 and _rank() == 0
                and not torch.cuda.is_current_stream_capturing()):
            rec = _S.setdefault('dec', [])
            rec.append((info['layer'], topk_ids.tolist()))
            if len(rec) % 4000 == 0:
                import json as _json
                with open('/opt/deepseek-v41/rebase-evidence/rc/decode-routes-rank0.json', 'w') as fh:
                    _json.dump({'parts': rec, 'emap': {L: i['emap'].tolist() for L, i in (_S.get('cold_infos') or {}).items()}}, fh)
        _tm = os.environ.get('DSV4_KP_IQ_TIME') == '1' and not torch.cuda.is_current_stream_capturing()
        if _tm:
            _e0 = torch.cuda.Event(enable_timing=True); _e1 = torch.cuda.Event(enable_timing=True); _e0.record()
        compared = os.environ.get('DSV4_KP_IQ_COMPARE_MARKER') and _compare_iq_paths(
            self, output, hidden_states, info, topk_weights, topk_ids, expert_map)
        if not compared:
            if (os.environ.get('DSV4_KP_IQ_BAL') == '1' and os.environ.get('DSV4_KP_IQ_XCHG') == '1' and 'glob_ids' in info
                    and topk_ids.numel() >= int(os.environ.get('DSV4_KP_IQ_XCHG_MIN', '256')) and not torch.cuda.is_current_stream_capturing()):
                _iq_forward_bal(self, output, hidden_states, info, topk_weights, topk_ids, expert_map)
            else:
                _iq_forward(self, output, hidden_states, info, topk_weights, topk_ids, expert_map)
        if _tm:
            _e1.record(); _e1.synchronize()
            b = 'prefill' if hidden_states.shape[0] >= 64 else 'decode'
            st = _S.setdefault('time_' + b, [0, 0.0, 0])
            st[0] += 1; st[1] += _e0.elapsed_time(_e1); st[2] += hidden_states.shape[0]
            if b == 'prefill':
                em = info.get('emap')
                loc = (expert_map[topk_ids.reshape(-1).long()] >= 0).sum().item() if expert_map is not None else topk_ids.numel()
                rc = _S.setdefault('rc', [])
                rc.append((info['layer'], hidden_states.shape[0], int(loc), round(_e0.elapsed_time(_e1), 3)))
                if _rank() == 0 and hidden_states.shape[0] >= 512:
                    bc = torch.bincount(topk_ids.reshape(-1).long(), minlength=info.get('n_glob', 384)).tolist()
                    em_cpu = info.get('emap_owner_cpu')
                    if em_cpu is None and expert_map is not None:
                        em_cpu = info['emap_owner_cpu'] = expert_map.tolist()
                    _S.setdefault('bc', []).append((info['layer'], hidden_states.shape[0], bc, em_cpu if len(_S.get('bc', [])) < 40 else None))
                if len(rc) % 200 == 0:
                    import json as _json
                    d = '/opt/deepseek-v41/rebase-evidence/rc'
                    with open(os.path.join(d, 'iq-routes-rank%d.json' % _rank()), 'w') as fh:
                        _json.dump(rc, fh)
                    if _S.get('bc'):
                        with open(os.path.join(d, 'iq-bincount-rank0.json'), 'w') as fh:
                            _json.dump(_S['bc'], fh)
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
