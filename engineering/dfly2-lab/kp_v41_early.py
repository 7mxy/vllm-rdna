"""Early cold-expert reads for decode (DSV4_KP_IQ_EARLY=R, launcher IQ_EARLY=R; needs IQ_STREAM_LOAD + IQ_LRU).

At layer L's MoE (decode-sized steps, <= 16 rows) two kernels predict and stage layer L+1's cold experts:
  kp_early.pick (current stream): layer L+1's router on layer L's MoE input, top-6 per row, local experts that are cold in
      emap(L+1) -> plan up to R (most rows first); first restores the previous plan's emap entries.
  kp_early.copy (side stream, after pick): copies the planned experts' w1/w3/w2 bytes from the pinned host pool into the R
      reserved VRAM slots of layer L+1 (kp_v41_iq reserves the last R LRU slots), then publishes emap(L+1)[e] = slot.
The current stream joins the side stream before layer L+1's MoE or at the end of the CUDA graph segment, whichever comes first.
The expert GEMV kernels then read the same bytes from VRAM instead of host memory -> outputs bitwise identical. FT41d: next-layer
router recall 72%. No effect unless the env var is set."""
import os, time, re, sys
import torch

R = int(os.environ.get('DSV4_KP_IQ_EARLY', '0') or 0)
LIB = os.environ.get('DSV4_KP_IQ_EARLY_LIB', '/opt/deepseek-v41/kernels/kp_v41/early/build/e1/kp_early_e1.so')
CHUNKS = int(os.environ.get('DSV4_KP_IQ_EARLY_CHUNKS', '32'))
MINCNT = int(os.environ.get('DSV4_KP_IQ_EARLY_MINCNT', '1'))     # e2 lib: stage only experts picked by >= MINCNT rows
STATS = os.environ.get('DSV4_KP_IQ_EARLY_STATS', '0') == '1'      # count staged vs actually-used (touch row) experts
_S = {'mods': {}, 'bufs': {}, 'stream': None, 'pending': [], 'loaded': False, 'n': 0, 'logits': None}


def _log(m):
    sys.stderr.write('[kp-v41-early] %s\n' % m); sys.stderr.flush()


def _join():
    if _S['pending']:
        cur = torch.cuda.current_stream()
        for ev in _S['pending']:
            cur.wait_event(ev)
        _S['pending'] = []


def _layer_of(mod):
    L = getattr(mod, '_kp_early_L', None)
    if L is None:
        m = re.search(r'layers\.(\d+)\.', getattr(mod.experts, 'layer_name', '') or '')
        L = mod._kp_early_L = int(m.group(1)) if m else -1
    return L


def _bufs(L, dev, nloc):
    b = _S['bufs'].get(L)
    if b is None:
        plan = torch.full((4 * R,), -1, dtype=torch.int32, device=dev); plan[3::4] = 0
        b = _S['bufs'][L] = {'plan': plan, 'cnt': torch.zeros(2, dtype=torch.int32, device=dev)}
    return b


def _stage_next(mod, x):
    import kp_v41_iq as Q
    L = _layer_of(mod)
    nxt = _S['mods'].get(L + 1)
    infos = Q._S.get('cold_infos') or {}
    info = infos.get(L + 1)
    if nxt is None or info is None or 'early' not in info or nxt.gate.tid2eid is not None:
        return
    gm = getattr(nxt, '_kp_early_gmap', None)
    if gm is None:
        em = getattr(nxt.experts, 'expert_map', None)
        if em is None:
            return
        gm = nxt._kp_early_gmap = em.to(torch.int32).contiguous()
    dev = x.device
    if _S['logits'] is None:
        _S['logits'] = torch.zeros(16, nxt.gate.weight.shape[0], dtype=torch.float32, device=dev)
        _S['stream'] = torch.cuda.Stream(device=dev)
        _S['empty'] = torch.empty(0, dtype=torch.bool, device=dev)
        _S['nobias'] = torch.empty(0, dtype=torch.float32, device=dev)
    emap = info['emap']; b = _bufs(L + 1, dev, emap.numel())
    T = x.shape[0]
    pad = None
    try:
        from vllm.forward_context import get_forward_context, is_forward_context_available
        if is_forward_context_available():
            ip = get_forward_context().is_padding
            pad = ip[:T] if ip is not None else None
    except Exception:
        pad = None
    bias = nxt.gate.e_score_correction_bias
    xin = x if x.stride(1) == 1 else x.contiguous()
    torch.ops.kp_early.pick(xin, nxt.gate.weight, bias if bias is not None else _S['nobias'], emap, gm,
                            pad if pad is not None and pad.dtype == torch.bool else _S['empty'], _S['logits'], b['cnt'][:1], b['plan'],
                            info['early']['base'], info['early']['R'], nxt.n_activated_experts, MINCNT)
    cur = torch.cuda.current_stream(); st = _S['stream']
    ev0 = torch.cuda.Event(); ev0.record(cur); st.wait_event(ev0)
    with torch.cuda.stream(st):
        torch.ops.kp_early.copy(b['plan'], info['early']['R'], CHUNKS, info['w1'][0], info['w3'][0], info['w2'][0],
                                info['w1'][3], info['w3'][3], info['w2'][3], emap, b['cnt'][1:])
        ev1 = torch.cuda.Event(); ev1.record(st)
    _S['pending'].append(ev1)
    _S.setdefault('keep', []).extend((ev0, ev1)); _S['keep'] = _S['keep'][-4096:]
    _S['n'] += 1
    if _S['n'] == 1:
        _log('first stage: layer %d -> %d, T %d, R %d, base slot %d, gate %s %s' % (
            L, L + 1, T, info['early']['R'], info['early']['base'], tuple(nxt.gate.weight.shape), nxt.gate.weight.dtype))


def _stats_after(L, dev):
    # layer L's MoE has run: its touch row now marks the local experts it used; compare with what was staged for L
    import kp_v41_iq as Q
    b = _S['bufs'].get(L); info = (Q._S.get('cold_infos') or {}).get(L)
    if b is None or info is None or info.get('lru') is None:
        return
    if _S.get('stats') is None:
        _S['stats'] = torch.zeros(2, dtype=torch.int32, device=dev); _S['stats_t'] = time.time()
    torch.ops.kp_early.stats(b['plan'], info['early']['R'], info['lru']['touch'], _S['stats'])


def _stats_log():
    st = _S.get('stats')
    if st is None or time.time() - _S['stats_t'] < 60:
        return
    a, u = st.tolist(); _S['stats_t'] = time.time()
    _log('stats: staged %d used %d (%.1f%%)' % (a, u, 100.0 * u / max(a, 1)))


def install(mod):
    if R <= 0:
        return
    if not _S['loaded']:
        torch.ops.load_library(LIB); _S['loaded'] = True
    cls = mod.DeepseekV4MoE
    orig = cls.forward

    def forward(self, hidden_states, input_ids=None):
        L = _layer_of(self)
        if L >= 0:
            _S['mods'].setdefault(L, self)
        _join()                                   # layer L's own staged experts must be published before its MoE runs
        if 0 <= L and hidden_states.shape[0] <= 16 and hidden_states.dtype == torch.bfloat16:
            _stage_next(self, hidden_states)
        out = orig(self, hidden_states, input_ids)
        if STATS and L >= 0 and hidden_states.shape[0] <= 16:
            _stats_after(L, hidden_states.device)
        elif STATS and L == 0 and not torch.cuda.is_current_stream_capturing():
            _stats_log()
        return out
    cls.forward = forward

    from vllm.compilation import breakable_cudagraph as bc
    C = bc.BreakableCUDAGraphCapture
    if not getattr(C._end_segment, '_kp_early', False):
        oend = C._end_segment

        def _end_segment(self):
            if self._capturing:
                _join()                           # side-stream work forked in this segment must rejoin before capture_end
            return oend(self)
        _end_segment._kp_early = True
        C._end_segment = _end_segment
    _log('installed: next-layer cold-expert staging, R=%d, lib %s' % (R, LIB))
