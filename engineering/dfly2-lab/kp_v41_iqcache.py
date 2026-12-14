"""Decode cold-expert VRAM cache (DSV4_KP_IQ_LRU=C, launcher IQ_LRU=C; requires IQ_STREAM_LOAD=1).

Per layer and rank, the last C hot slots hold recently used experts (LRU) instead of a fixed set. _iq_forward marks every
local expert a decode step touches (graph-safe index_fill_ into lru['touch']). Between steps (Python wrapper around
DeepseekV41LLMForCausalLM.forward, never inside graph capture) this module:
  B) installs experts whose host->slot copies have finished: emap[e] = slot;
  A) reads the previous decode step's touches, refreshes LRU recency, and for touched experts that were served from host
     memory picks the least-recently-used slot, first evicts its owner (emap -> host) on the main stream, then copies the
     new expert's bytes (w1, w3, w2) from the pinned host pool into the slot on a side stream ordered after everything
     already queued. The expert becomes VRAM-resident two steps later.
The kernels read emap/w_hot/w_cold at run time, so graphs stay valid. Weights are byte-identical wherever they are read
from, and the GEMV math is unchanged -> outputs are bitwise identical with or without the cache. Prefill steps only clear
touches. Offline sim on a 3000-token decode: route miss 45.6% (static 45 hot) -> 7.9% (29 static + 16 LRU)."""
import collections, os, sys
import torch

_M = {'installed': False, 'stream': None, 'pending': [], 'touch_host': None, 'touch_ev': None, 'touch_valid': False,
      'lru': {}, 'steps': 0, 'installs': 0, 'misses': 0, 'hits': 0, 'keep': []}


_POL = {'lfu': os.environ.get('DSV4_KP_IQ_LRU_POLICY') == 'lfu', 'decay': float(os.environ.get('DSV4_KP_IQ_LFU_DECAY', '0.98')),
        'admit': float(os.environ.get('DSV4_KP_IQ_LFU_ADMIT', '1.0'))}


def _log(m):
    sys.stderr.write('[kp-v41-iqcache] %s\n' % m); sys.stderr.flush()


def _infos():
    import kp_v41_iq as Q
    return Q._S.get('lru_infos') or {}


def _push_emap(info):
    m = torch.tensor(info['lru']['mirror'], dtype=torch.int32).pin_memory()
    info['emap'].copy_(m, non_blocking=True)
    _M['keep'].append(m)


def _pooled():
    import kp_v41_iq as Q
    return 'emap_pool' in Q._S and Q._S.get('pool_rows') == len(_infos()), Q._S


def _push_all(infos, dirty, cur):
    """Pooled path: write the dirty layers' mirrors into a pinned staging copy of the whole emap pool and send it with ONE
    H2D on the current stream (double-buffered; a staging buffer is reused only after its previous copy completed)."""
    _, S = _pooled()
    pool = S['emap_pool']
    if 'stage' not in _M:
        _M['stage'] = [pool.cpu().pin_memory(), pool.cpu().pin_memory()]
        _M['stage_ev'] = [None, None]; _M['stage_i'] = 0
    i = _M['stage_i'] = 1 - _M['stage_i']
    if _M['stage_ev'][i] is not None:
        _M['stage_ev'][i].synchronize()
    st = _M['stage'][i]
    other = _M['stage'][1 - i]
    st.copy_(other)                                   # carry the other buffer's latest rows
    for L in dirty:
        info = infos[L]
        st[info['_pool_row']] = torch.tensor(info['lru']['mirror'], dtype=torch.int32)
    pool.copy_(st, non_blocking=True)
    ev = torch.cuda.Event(); ev.record(cur); _M['stage_ev'][i] = ev


def _pre_step(decode):
    import time as _t
    _t0 = _t.perf_counter()
    try:
        _pre_step_inner(decode)
    finally:
        _M['t_pre'] = _M.get('t_pre', 0.0) + _t.perf_counter() - _t0


def _pre_step_inner(decode):
    infos = _infos()
    if not infos:
        return
    if _M['stream'] is None:
        dev = next(iter(infos.values()))['emap'].device
        _M['stream'] = torch.cuda.Stream(device=dev)
        for L, info in infos.items():
            _M['lru'][L] = collections.OrderedDict((e, None) for e in info['lru']['slot_owner'])
        _log('on: %d layers x %d LRU slots' % (len(infos), next(iter(infos.values()))['lru']['C']))
        if os.environ.get('DSV4_KP_IQ_LFU_ADMIT') and _POL['lfu']:
            _log('rank%d LFU decay=%g admit=%g' % (torch.distributed.get_rank(), _POL['decay'], _POL['admit']))
    _M['keep'] = _M['keep'][-256:]
    cur = torch.cuda.current_stream()
    dirty = set()
    # B) install finished copies
    still = []
    for L, slot, e, ev in _M['pending']:
        if ev.query():
            lr = infos[L]['lru']; lr['mirror'][e] = slot; lr['slot_owner'][slot - lr['base']] = e
            _M['lru'][L][e] = None; _M['lru'][L].move_to_end(e); dirty.add(L); _M['installs'] += 1
        else:
            still.append((L, slot, e, ev))
    _M['pending'] = still
    pending_slots = {(L, s) for L, s, _, _ in still}
    # A) previous decode step's touches
    process = _M['touch_valid'] and decode and _M['touch_ev'].query()   # never block the CPU on the GPU
    if process:
        th = _M['touch_host']
        maxn = int(os.environ.get('DSV4_KP_IQ_LRU_MAX_INSTALLS', '48'))
        plan = []
        for i, L in enumerate(sorted(infos)):
            lr = infos[L]['lru']; rec = _M['lru'][L]
            touched = th[i, :lr['n_local']].nonzero().flatten().tolist()
            tset = set(touched)
            lfu = _POL['lfu']
            if lfu:
                fq = _M.setdefault('freq', {}).setdefault(L, {})
                stp = _M['steps']
                for e in touched:
                    v, s0 = fq.get(e, (0.0, stp))
                    fq[e] = (v * (_POL['decay'] ** (stp - s0)) + 1.0, stp)
            for e in touched:
                if e in rec:
                    rec.move_to_end(e); _M['hits'] += 1
                elif lr['mirror'][e] < 0:
                    _M['misses'] += 1
                    if e in lr['host_idx']:
                        plan.append((L, e))
            for L2, e in [p for p in plan if p[0] == L]:
                # victim: least recently used cached expert not touched this step and not mid-install
                if lfu:
                    # frequency-aware: evict the cached expert with the lowest decayed hit count (LRU order breaks ties),
                    # and only admit the missed expert if it is used more often than that victim (no thrashing).
                    def _f(x):
                        v, s0 = fq.get(x, (0.0, stp)); return v * (_POL['decay'] ** (stp - s0))
                    cands = [v for v in rec if v not in tset and (L, lr['mirror'][v]) not in pending_slots]
                    victim = min(cands, key=_f) if cands else None
                    if victim is None or _f(e) <= _f(victim) * _POL['admit']:
                        continue
                else:
                    victim = next((v for v in rec if v not in tset), None)
                if victim is None:
                    continue
                slot = lr['mirror'][victim]
                if slot < lr['base'] or (L, slot) in pending_slots or victim not in lr['host_idx']:
                    continue
                del rec[victim]
                lr['mirror'][victim] = -1 - lr['host_idx'][victim]
                dirty.add(L)
                plan_slot = (L, slot, e)
                _M.setdefault('_go', []).append(plan_slot)
                pending_slots.add((L, slot))
                if len(_M['_go']) >= maxn:
                    break
            if len(_M.get('_go', [])) >= maxn:
                break
    if dirty:                                     # evictions (and installs) reach the GPU before this step's kernels
        if _pooled()[0]:
            _push_all(infos, sorted(dirty), cur)
        else:
            for L in sorted(dirty):
                _push_emap(infos[L])
    go = _M.pop('_go', [])
    if go:
        mark = torch.cuda.Event(); mark.record(cur)    # after previous steps' kernels and this step's emap evictions
        st = _M['stream']; st.wait_event(mark)
        with torch.cuda.stream(st):
            for L, slot, e in go:
                info = infos[L]; j = info['lru']['host_idx'][e]
                for w in ('w1', 'w3', 'w2'):
                    hot, cold = info[w][0], info[w][3]
                    hot[slot].copy_(cold._kp_host[j], non_blocking=True)
                ev = torch.cuda.Event(); ev.record(st)
                _M['pending'].append((L, slot, e, ev))
    if process or not decode:
        _M['touch_valid'] = False


def _post_step(decode):
    import time as _t
    _t0 = _t.perf_counter()
    try:
        _post_step_inner(decode)
    finally:
        _M['t_post'] = _M.get('t_post', 0.0) + _t.perf_counter() - _t0


def _post_step_inner(decode):
    infos = _infos()
    if not infos:
        return
    Ls = sorted(infos)
    pooled, S = _pooled()
    if _M['touch_host'] is None:
        _M['touch_host'] = torch.zeros(len(Ls), infos[Ls[0]]['lru']['n_local'] + 1, dtype=torch.int32).pin_memory()
        if pooled:   # rows of touch_host follow sorted(L); map pool rows to that order once
            _M['row_order'] = [infos[L]['_pool_row'] for L in Ls]
            _M['row_identity'] = _M['row_order'] == list(range(len(Ls)))
    if decode and not _M['touch_valid']:
        if pooled and _M['row_identity']:
            _M['touch_host'].copy_(S['touch_pool'], non_blocking=True)
        else:
            for i, L in enumerate(Ls):
                _M['touch_host'][i].copy_(infos[L]['lru']['touch'], non_blocking=True)
        ev = torch.cuda.Event(); ev.record(torch.cuda.current_stream()); _M['touch_ev'] = ev; _M['touch_valid'] = True
    if pooled:
        S['touch_pool'].zero_()
    else:
        for L in Ls:
            infos[L]['lru']['touch'].zero_()
    _M['steps'] += 1
    if _M['steps'] % 100 == 0:
        tot = _M['hits'] + _M['misses']
        _log('steps %d: LRU hits %d misses %d (miss %.3f of LRU-region touches), installs %d; host ms/step pre %.2f post %.2f (pooled %s)' % (
            _M['steps'], _M['hits'], _M['misses'], _M['misses'] / max(tot, 1), _M['installs'],
            1e3 * _M.get('t_pre', 0.0) / _M['steps'], 1e3 * _M.get('t_post', 0.0) / _M['steps'], pooled))


def install(mod):
    """Hook the per-step runner entry (outside torch.compile / CUDA graphs): vllm.v1.worker.gpu.model_runner.GPUModelRunner.execute_model."""
    if int(os.environ.get('DSV4_KP_IQ_LRU', '0')) <= 0 or _M['installed']:
        return
    cls = mod.GPUModelRunner
    orig = cls.execute_model

    def execute_model(self, scheduler_output, *a, **k):
        n = int(getattr(scheduler_output, 'total_num_scheduled_tokens', 0) or 0)
        active = n > 0 and not torch.cuda.is_current_stream_capturing()
        decode = active and n <= int(os.environ.get('DSV4_KP_IQ_LRU_DECODE_MAX', '64'))
        if active:
            _pre_step(decode)
        out = orig(self, scheduler_output, *a, **k)
        if active:
            _post_step(decode)
        return out
    cls.execute_model = execute_model
    _M['installed'] = True
    _log('installed on GPUModelRunner.execute_model')
