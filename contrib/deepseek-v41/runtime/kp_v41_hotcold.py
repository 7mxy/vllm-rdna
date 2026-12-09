"""Per-expert hot/cold residency for the RDNA2 MXFP4 MoE (V4.1 REAP192 on 4xV620), arm-only.

Boot with ALL routed-expert weights UVA-offloaded (--cpu-offload-gb big --cpu-offload-params
experts.w13_weight experts.w2_weight). Then per MoE layer, after loading:
  hot  = top-H local experts by router histogram  -> copied into VRAM tensors
  cold = the rest                                  -> compact pinned host tensor, read zero-copy via UVA
_apply_bf16_fast is replaced by a two-pass version: the SAME ordered split-K GEMM runs once over hot routes and
once over cold routes, writing into the SAME per-route FP32 buffers. The ordered reduce only touches the rows of
the routes it was given (out[route] += partials in ascending K on a pre-zeroed buffer), so every route row is
produced by bit-identical arithmetic regardless of tier -> output equals the single-tensor path bit for bit.

Env:
  DSV4_KP_MOE_HIST=<dir>        record per-layer global-expert histograms (rank files, json, every 64 calls)
  DSV4_KP_HOTCOLD=1             enable the split
  DSV4_KP_HOT_PER_LAYER=H       hot experts per layer per rank (default 28 of 48)
  DSV4_KP_HOT_HIST=<dir>        histogram dir from a previous run (missing -> hot = lowest local ids)
"""
import glob, json, os, sys
import torch

_ST = {'hist': {}, 'calls': 0, 'split_layers': 0, 'hot_bytes': 0, 'cold_bytes': 0}


def _log(m):
    sys.stderr.write('[kp-v41-hotcold] %s\n' % m); sys.stderr.flush()


def _rank():
    try:
        import torch.distributed as d
        return d.get_rank() if d.is_initialized() else 0
    except Exception:
        return 0


def _load_hist(name):
    d = os.environ.get('DSV4_KP_HOT_HIST')
    if not d:
        return None
    tot = None
    for f in glob.glob(os.path.join(d, 'hist-rank*.json')):
        h = json.load(open(f)).get(name)
        if h is None:
            continue
        t = torch.tensor(h, dtype=torch.float64)
        tot = t if tot is None else tot + t
    return tot


def _dump_hist():
    d = os.environ.get('DSV4_KP_MOE_HIST')
    if not d:
        return
    os.makedirs(d, exist_ok=True)
    out = {k: v.cpu().tolist() for k, v in _ST['hist'].items()}
    p = os.path.join(d, 'hist-rank%d.json' % _rank())
    json.dump(out, open(p + '.tmp', 'w')); os.replace(p + '.tmp', p)


def _split_layer(self, layer):
    from vllm.utils.torch_utils import get_accelerator_view_from_cpu_tensor
    w13, w2 = layer.w13_weight, layer.w2_weight
    # The MXFP4 repack re-registers the params and drops the UVA marker, so the marker cannot be trusted here.
    # DSV4_KP_HOTCOLD_ALL=1: split every MoE layer (correct wherever the source bytes live; index_select copies).
    if os.environ.get('DSV4_KP_HOTCOLD_ALL', '1') != '1' and not (getattr(w13, '_vllm_is_uva_offloaded', False) and getattr(w2, '_vllm_is_uva_offloaded', False)):
        _log('layer %s experts not UVA-offloaded; split skipped' % getattr(layer, 'layer_name', '?'))
        return
    E = w13.shape[0]
    H = min(E, int(os.environ.get('DSV4_KP_HOT_PER_LAYER', '28')))
    dev = layer.w13_weight_scale.device
    emap = getattr(layer, 'expert_map', None)
    if emap is None:
        emap = getattr(layer, '_expert_map', None)
    if emap is None:
        glob_of_local = torch.arange(E)
        G = E
    else:
        em = emap.detach().cpu()
        G = em.numel()
        glob_of_local = torch.full((E,), -1, dtype=torch.long)
        for g in range(G):
            l = int(em[g])
            if l >= 0:
                glob_of_local[l] = g
    name = getattr(layer, 'layer_name', None) or 'layer%d' % _ST['split_layers']
    hist = _load_hist(name)
    if hist is not None and hist.numel() == G:
        score = hist[glob_of_local]
        order = torch.argsort(-score, stable=True)
    else:
        order = torch.arange(E)
    hot = torch.sort(order[:H]).values
    cold = torch.sort(order[H:]).values
    hot_d, cold_d = hot.to(dev), cold.to(dev)

    def tier_maps(sel):
        m = torch.full((G,), -1, dtype=torch.int32)
        for i, l in enumerate(sel.tolist()):
            m[int(glob_of_local[l])] = i
        return m.to(dev)

    t = {}
    t['w13_hot'] = w13.data.index_select(0, hot_d).contiguous()            # -> VRAM copy of the hot experts
    t['w2_hot'] = w2.data.index_select(0, hot_d).contiguous()
    # cold tier = the ORIGINAL (host-resident, UVA) tensors addressed with original local ids: no copy, no extra pin
    t['w13_cold'], t['w2_cold'] = w13.data, w2.data
    t['s13_hot'] = layer.w13_weight_scale.index_select(0, hot_d).contiguous()
    t['s2_hot'] = layer.w2_weight_scale.index_select(0, hot_d).contiguous()
    t['s13_cold'], t['s2_cold'] = layer.w13_weight_scale, layer.w2_weight_scale
    t['map_hot'] = tier_maps(hot)
    mc = torch.full((G,), -1, dtype=torch.int32)
    for l in cold.tolist():
        mc[int(glob_of_local[l])] = int(l)
    t['map_cold'] = mc.to(dev)
    t['G'] = G; t['name'] = name; t['n_hot'] = int(H); t['n_cold'] = int(cold.numel())
    torch.cuda.synchronize()
    self._kp_tiers = t
    _ST['split_layers'] += 1
    _ST['hot_bytes'] += t['w13_hot'].nbytes + t['w2_hot'].nbytes
    _ST['cold_bytes'] += (t['w13_cold'].nbytes + t['w2_cold'].nbytes) * t['n_cold'] // max(1, E)
    if _ST['split_layers'] % 10 == 0 or _ST['split_layers'] == 1:
        _log('rank%d split %d layers: hot %.1f GiB VRAM, cold %.1f GiB pinned (H=%d/%d, hist=%s)' % (
            _rank(), _ST['split_layers'], _ST['hot_bytes'] / 2**30, _ST['cold_bytes'] / 2**30, H, E, hist is not None))


def install():
    from vllm.model_executor.layers.fused_moe.experts import rdna2_mxfp4_moe as M
    cls = M.RDNA2Mxfp4MoEExperts
    orig_pwal = cls.process_weights_after_loading
    orig_fast = cls._apply_bf16_fast
    do_split = os.environ.get('DSV4_KP_HOTCOLD') == '1'
    do_hist = bool(os.environ.get('DSV4_KP_MOE_HIST'))

    def process_weights_after_loading(self, layer):
        orig_pwal(self, layer)
        self._kp_name = getattr(layer, 'layer_name', None) or 'moe%d' % id(layer)
        if do_split:
            _split_layer(self, layer)

    def _apply_bf16_fast(self, output, hidden_states, w1, w2, topk_weights, topk_ids, global_num_experts, expert_map):
        if do_hist and not torch.cuda.is_current_stream_capturing():
            key = getattr(self, '_kp_name', 'moe')
            n = global_num_experts if global_num_experts > 0 else w1.shape[0]
            h = _ST['hist'].get(key)
            b = torch.bincount(topk_ids.reshape(-1).to(torch.int64).clamp(min=0), minlength=n)[:n]
            _ST['hist'][key] = b if h is None else h + b
            _ST['calls'] += 1
            if _ST['calls'] % 64 == 0:
                _dump_hist()
        t = getattr(self, '_kp_tiers', None)
        if t is None:
            return orig_fast(self, output, hidden_states, w1, w2, topk_weights, topk_ids, global_num_experts, expert_map)
        return _two_pass(self, M, t, output, hidden_states, topk_weights, topk_ids)

    cls.process_weights_after_loading = process_weights_after_loading
    cls._apply_bf16_fast = _apply_bf16_fast
    _log('installed (split=%s hist=%s)' % (do_split, do_hist))


def _two_pass(self, M, t, output, hidden_states, topk_weights, topk_ids):
    """Same math as RDNA2Mxfp4MoEExperts._apply_bf16_fast (FP8-dot branch), GEMMs issued per tier."""
    if not M._BF16_FP8_DOT:
        raise RuntimeError('kp_v41_hotcold requires VLLM_RDNA2_MOE_FP8_DOT=1')
    topk = topk_ids.size(1)
    num_tokens = hidden_states.size(0)
    bm = M._block_size_m(num_tokens)
    dev = hidden_states.device
    tiers = []
    for tag in ('hot', 'cold'):
        s, e, n = M.moe_align_block_size(topk_ids, bm, t['G'], t['map_' + tag], ignore_invalid_experts=True)
        tiers.append((tag, s, e, n))
    gate_up = torch.zeros(num_tokens * topk, t['w13_hot'].shape[2] if t['n_hot'] else t['w13_cold'].shape[2], dtype=torch.float32, device=dev)
    qi, qs = M._dynamic_fp8_quantize(hidden_states)
    gemm = M.ops.moe_mxfp4_fp8_gemm_rdna2
    for tag, s, e, n in tiers:
        if t['n_' + tag]:
            M._mxfp4_fp8_gemm_deterministic(gemm, qi, qs, gate_up, t['w13_' + tag], t['s13_' + tag], s, e, n, topk, bm, dev)
    gate, up = gate_up.to(torch.bfloat16).float().chunk(2, dim=-1)
    limit = getattr(self.quant_config, 'gemm1_clamp_limit', None)
    if limit is not None:
        gate = gate.clamp(max=float(limit)); up = up.clamp(min=-float(limit), max=float(limit))
    act = torch.nn.functional.silu(gate) * up
    act *= topk_weights.reshape(-1, 1)
    di, ds = M._dynamic_fp8_quantize(act.to(torch.bfloat16))
    down = torch.zeros(num_tokens * topk, hidden_states.shape[-1], dtype=torch.float32, device=dev)
    for tag, s, e, n in tiers:
        if t['n_' + tag]:
            M._mxfp4_fp8_gemm_deterministic(gemm, di, ds, down, t['w2_' + tag], t['s2_' + tag], s, e, n, 1, bm, dev)
    out = down.to(torch.bfloat16).float().view(num_tokens, topk, -1)
    output.copy_(out.sum(dim=1).to(output.dtype))


def install_convert_keep_host():
    """The RDNA2 MXFP4 repack (permute().contiguous()) materializes UVA-offloaded expert weights as NEW VRAM tensors,
    silently undoing the offload (and OOMing at full offload). Keep them host-resident: the repack runs on the GPU one
    layer at a time (transient), then the repacked bytes are written back IN PLACE into the param's own pinned host
    buffer (same nbytes, int32 view of the same E2M1 nibbles) and returned as a UVA view. Pure byte movement."""
    from vllm.model_executor.layers.fused_moe.oracle import mxfp4 as O
    from vllm.utils.torch_utils import get_accelerator_view_from_cpu_tensor
    import vllm.model_executor.layers.quantization.mxfp4 as Q

    def back_to_host(g, src):
        host = getattr(src, '_kp_host', None)
        if host is None:
            hb = torch.empty(g.shape, dtype=g.dtype, device='cpu', pin_memory=True)
            hb.copy_(g)
        else:
            flat = host.reshape(-1).view(torch.uint8)
            assert flat.numel() == g.numel() * g.element_size(), 'repack changed byte size'
            hb = flat.view(g.dtype).view(g.shape)
            torch.cuda.synchronize()
            hb.copy_(g)
            torch.cuda.synchronize()
        v = get_accelerator_view_from_cpu_tensor(hb)
        v._vllm_is_uva_offloaded = True
        v._kp_host = hb
        return v

    def wrap(orig):
        def convert(*a, **kw):
            w13_in, w2_in = kw.get('w13_weight'), kw.get('w2_weight')
            off13 = getattr(w13_in, '_vllm_is_uva_offloaded', False)
            off2 = getattr(w2_in, '_vllm_is_uva_offloaded', False)
            out = list(orig(*a, **kw))
            if kw.get('mxfp4_backend') == O.Mxfp4MoeBackend.MXF4_RDNA2 and (off13 or off2):
                if off13:
                    out[0] = back_to_host(out[0], w13_in)
                if off2:
                    out[1] = back_to_host(out[1], w2_in)
                torch.cuda.empty_cache()
                _ST['kept_host'] = _ST.get('kept_host', 0) + 1
                if _ST['kept_host'] in (1, 10, 40):
                    _log('rank%d kept %d layers of repacked experts in their pinned host buffers' % (_rank(), _ST['kept_host']))
            return tuple(out)
        return convert

    for nm in ('convert_gpt_oss_weight_to_mxfp4_moe_kernel_format', 'convert_weight_to_mxfp4_moe_kernel_format'):
        orig = getattr(O, nm, None)
        if orig is None:
            continue
        w = wrap(orig)
        setattr(O, nm, w)
        if getattr(Q, nm, None) is orig:
            setattr(Q, nm, w)
    _log('installed convert-keep-host (both converters, in-place)')
