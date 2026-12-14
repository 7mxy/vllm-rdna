"""Lab-only (DSV4_KP_ATTN_REPLAY=1): replay each layer's eager decode attention segment as a recorded graph.

DeepseekV4Attention._sparse_indexer_and_attn (indexer + sparse MLA) is an eager break in the PIECEWISE breakable graphs, so
every decode step launches its ~30-60 kernels per layer from Python. For decode-only steps (<= MAXROWS rows) this wrapper
records the call once per key into a CUDA graph and replays it afterwards.

Key (exactness by construction): the layout (data_ptr, shape, stride, dtype) of every tensor argument; a per-step digest of the
whole attn_metadata dict (every tensor's layout, every python scalar, small CPU tensors by value; objects deduped by id); the
layouts of the top-k ragged tensors already cached on this layer's index source. A value that the Python code reads on the
host therefore changes the key instead of being baked into a stale graph. The one Python side effect of the call (the index
source's _topk_ragged_cache) is restored from what the recording left.
CHECK (DSV4_KP_ATTN_REPLAY_CHECK=N): the first N replays of each entry, and every CHECK_EVERY-th after, also run eager and
compare the output and the shared top-k buffer bitwise; on a mismatch the entry is dropped and the eager result is kept.
Use with TOPK_REPLAY=0 (this graph already contains the top-k pack). Default off."""
import collections, dataclasses, os, re, sys, time
import torch

ON = os.environ.get('DSV4_KP_ATTN_REPLAY') == '1'
CHECK = int(os.environ.get('DSV4_KP_ATTN_REPLAY_CHECK', '0') or 0)
CHECK_EVERY = int(os.environ.get('DSV4_KP_ATTN_REPLAY_CHECK_EVERY', '0') or 0)
MAXROWS = int(os.environ.get('DSV4_KP_ATTN_REPLAY_MAXROWS', '16'))
DEBUG = int(os.environ.get('DSV4_KP_ATTN_REPLAY_DEBUG', '0') or 0)
DEBUG_SKIP = int(os.environ.get('DSV4_KP_ATTN_REPLAY_DEBUG_SKIP', '400') or 0)   # log what changed in the key for the first N re-records
BUCKET = int(os.environ.get('DSV4_KP_ATTN_REPLAY_BUCKET', '2048') or 0)
MINLEN = int(os.environ.get('DSV4_KP_ATTN_REPLAY_MINLEN', '0') or 0)
MAXENT = int(os.environ.get('DSV4_KP_ATTN_REPLAY_ENTRIES', '4'))
_S = {'md': None, 'dig': None, 'digs': {}, 'stream': None, 'c': collections.Counter(), 't': 0.0, 'bad': set(), 'desc': {}, 'lastkey': {}, 'ndiff': 0}


def _log(m):
    sys.stderr.write('[kp-v41-attnreplay] %s\n' % m); sys.stderr.flush()


def _lay(t):
    return (t.data_ptr(), tuple(t.shape), tuple(t.stride()), t.dtype, t.device.type)


def _desc(x, out, seen, depth, name=''):
    if isinstance(x, torch.Tensor):
        if x.device.type == 'cpu':
            out.append((name, 'cpu', tuple(x.shape), x.dtype, tuple(x.reshape(-1).tolist()) if x.numel() <= 256 else ('big', x.data_ptr())))
        else:
            out.append((name,) + _lay(x))
    elif isinstance(x, (int, float, bool, str)) or x is None:
        out.append((name, x))
    elif depth > 4:
        out.append((name, 'deep', type(x).__name__, id(x)))
    elif dataclasses.is_dataclass(x):
        i = id(x)
        if i in seen:
            out.append((name, 'ref', seen[i])); return
        seen[i] = len(seen)
        out.append((name, type(x).__name__))
        for f in dataclasses.fields(x):
            _desc(getattr(x, f.name, None), out, seen, depth + 1, name + '.' + f.name)
    elif isinstance(x, (list, tuple)):
        out.append((name, 'seq', len(x)))
        for j, v in enumerate(x[:64]):
            _desc(v, out, seen, depth + 1, '%s[%d]' % (name, j))
    elif isinstance(x, dict):
        out.append((name, 'dict', len(x)))
        for k in sorted(x, key=str)[:256]:
            _desc(x[k], out, seen, depth + 1, name + '/' + str(k))
    else:
        # unknown object: identity only (a new object each step makes the key miss, never a stale replay)
        out.append((name, 'obj', type(x).__name__, id(x)))


def _digest(ctx, md):
    # ForwardContext is created per forward call; holding both refs means a reused id can never alias a stale digest
    if ctx is _S.get('ctx') and md is _S['md']:
        return _S['dig']
    out = []
    _desc(md, out, {}, 0)
    key = tuple(out)
    d = _S['digs'].get(key)
    if d is None:
        if len(_S['digs']) > 4096:
            _S['digs'].clear()
        d = _S['digs'][key] = len(_S['digs']) + 1 + 1000000 * _S['c']['digest_reset']
    _S['ctx'] = ctx; _S['md'] = md; _S['dig'] = d; _S['desc'][d] = key
    if len(_S['desc']) > 64:
        _S['desc'].pop(next(iter(_S['desc'])))
    return d


class _Entry:
    __slots__ = ('graph', 'after', 'reset', 'n', 'keep')

    def __init__(self):
        self.graph = None; self.after = None; self.reset = False; self.n = 0; self.keep = None


def _bucket(ctx, md, layer):
    # max_seq_len is a host int that changes every decode step and picks logits width / top-k kernel. Raise it once per
    # step to the next BUCKET multiple (capped at max_model_len) so the key repeats; upstream does the same with
    # max_model_len for FULL graphs. Only for steps whose shortest bound is >= MINLEN, where the indexer's
    # "all candidates" shortcut (max_seq_len // ratio <= topk) cannot flip: its thresholds 512*4 and 512*128 are
    # BUCKET multiples, so rounding up never crosses one.
    if ctx is _S.get('bctx'):
        return _S['bok']
    seen = set(); objs = []
    for v in md.values():
        if id(v) in seen:
            continue
        seen.add(id(v))
        m = getattr(v, 'max_seq_len', None)
        if isinstance(m, int):
            objs.append(v)
    ok = bool(objs) and min(o.max_seq_len for o in objs) >= MINLEN
    if ok:
        cap = int(getattr(layer, 'max_model_len', 0) or 0)
        for o in objs:
            b = -(-o.max_seq_len // BUCKET) * BUCKET
            o.max_seq_len = min(b, cap) if cap else b
    _S['bctx'] = ctx; _S['bok'] = ok
    return ok


def _diff(self, key):
    prev = _S['lastkey'].get(id(self)); _S['lastkey'][id(self)] = key
    if prev is None:
        return
    _S['nrec_dbg'] = _S.get('nrec_dbg', 0) + 1
    if _S['nrec_dbg'] <= DEBUG_SKIP:
        return
    _S['ndiff'] += 1
    msg = []
    if prev[0] != key[0]:
        a = {t[0]: t[1:] for t in _S['desc'].get(prev[0], ())}; b = {t[0]: t[1:] for t in _S['desc'].get(key[0], ())}
        groups = collections.OrderedDict()
        for n in sorted(set(a) | set(b)):
            if a.get(n) != b.get(n):
                g = re.sub(r'layers\.\d+\.', 'layers.*.', n)
                if g not in groups:
                    groups[g] = '%s: %s -> %s' % (g, str(a.get(n))[:70], str(b.get(n))[:70])
        msg.extend(groups.values())
    if prev[1] != key[1]:
        msg.append('args: ' + ', '.join('%d' % i for i, (x, y) in enumerate(zip(prev[1], key[1])) if x != y))
    if prev[2] != key[2]:
        msg.append('topk cache layout')
    _log('key diff layer %s (%d fields): %s' % (getattr(self, 'prefix', '?'), len(msg), ' | '.join(msg)[:3000]))


def _source(self):
    p = getattr(self, '_index_source_prefix', None)
    return self._static_forward_context.get(p) if p is not None else None


def install(mod):
    if not ON:
        return
    from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphCapture, eager_break_during_capture
    from vllm.config import CUDAGraphMode
    from vllm.forward_context import get_forward_context, is_forward_context_available
    cls = mod.DeepseekV4Attention
    deco = cls._sparse_indexer_and_attn
    inner = getattr(deco, '__wrapped__', None)
    if inner is None or getattr(inner, '_kp_ar', False):
        return

    def run(self, *args):
        if not is_forward_context_available():
            return inner(self, *args)
        ctx = get_forward_context()
        md = ctx.attn_metadata
        cap = BreakableCUDAGraphCapture.current()
        hs = args[0]
        if (ctx.cudagraph_runtime_mode != CUDAGraphMode.PIECEWISE or not isinstance(md, dict) or hs.shape[0] > MAXROWS
                or (cap is not None and not cap.replaying)):
            _S['c']['eager_other'] += 1
            if hs.shape[0] >= 2048 and _S['c']['record'] and ctx is not _S.get('trim_ctx'):
                # big eager step (prefill slice): hand back the cached-but-free blocks that decode-time recordings left
                # fragmented (FT46b/e OOMed on a 450 MiB prefill alloc with ~0.9 GiB reserved-unallocated)
                _S['trim_ctx'] = ctx; torch.cuda.empty_cache()
            return inner(self, *args)
        swa = md.get(self.swa_cache_layer.prefix) if hasattr(self, 'swa_cache_layer') else None
        if swa is None or getattr(swa, 'num_prefills', 1) != 0:
            _S['c']['eager_prefill'] += 1
            return inner(self, *args)
        if BUCKET and not _bucket(ctx, md, self):
            _S['c']['eager_short'] += 1
            return inner(self, *args)
        src = _source(self)
        cache = getattr(src, '_topk_ragged_cache', None) if src is not None and src is not self else None
        ckey = tuple(sorted((r, tuple(_lay(t) for t in v if isinstance(t, torch.Tensor))) for r, v in cache.items())) if cache else ()
        key = (_digest(ctx, md), tuple(_lay(a) if isinstance(a, torch.Tensor) else a for a in args), ckey)
        ents = self.__dict__.setdefault('_kp_ar', collections.OrderedDict())
        e = ents.get(key)
        if e is None:
            if (id(self), key) in _S['bad']:
                _S['c']['eager_bad'] += 1
                return inner(self, *args)
            return _record(self, args, src, ents, key)
        _S['c']['replay'] += 1
        e.n += 1
        chk = CHECK and (e.n <= CHECK or (CHECK_EVERY and e.n % CHECK_EVERY == 0))
        e.graph.replay()
        if src is not None:
            if e.reset or not hasattr(src, '_topk_ragged_cache'):
                src._topk_ragged_cache = dict(e.after)
            else:
                src._topk_ragged_cache.update(e.after)
        if chk:
            _check(self, args, src, ents, key, e)
        _periodic()
        return None

    def _record(self, args, src, ents, key):
        # One graph pool shared by every recorded graph (FT46: a pool per layer cost ~0.6 GiB and OOMed a later prefill).
        # Sharing is safe because nothing allocated inside a recording outlives it: the top-k tensors this call publishes
        # for later layers are copied (inside the graph) into static buffers allocated outside the pool.
        if _S['stream'] is None:
            _S['stream'] = torch.cuda.Stream(device=args[0].device)
            _S['pool'] = torch.cuda.graph_pool_handle()
        while len(ents) >= MAXENT:
            ents.popitem(last=False); _S['c']['evict'] += 1
        t0 = time.time()
        has = src is not None and hasattr(src, '_topk_ragged_cache')
        before = dict(src._topk_ragged_cache) if has else {}
        inner(self, *args)                                # phase 1: eager, this step's real result
        statics = {}
        if has:
            after = src._topk_ragged_cache
            new = dict(after) if src is self else {r: v for r, v in after.items() if before.get(r) is not v}
            for r, v in new.items():
                statics[r] = tuple(t.clone() if isinstance(t, torch.Tensor) else t for t in v)
            src._topk_ragged_cache = dict(statics) if src is self else dict(before)
            if src is not self:
                src._topk_ragged_cache.update(statics)
        # phase 2: capture the same call (records only, does not execute) with the cache as phase 1 saw it
        if has:
            src._topk_ragged_cache = dict(before)
        g = torch.cuda.CUDAGraph()
        cur = torch.cuda.current_stream(); st = _S['stream']
        st.wait_stream(cur)
        ok = True
        try:
            with torch.cuda.stream(st):
                g.capture_begin(pool=_S['pool'], capture_error_mode='thread_local')
                try:
                    inner(self, *args)
                    if has:
                        cap_after = src._topk_ragged_cache
                        for r, sv in statics.items():
                            for sd, tv in zip(sv, cap_after[r]):
                                if isinstance(sd, torch.Tensor):
                                    sd.copy_(tv)
                finally:
                    g.capture_end()
        except Exception as ex:                           # host sync / unsupported op: never replay this key
            ok = False
            _S['bad'].add((id(self), key)); _S['c']['record_fail'] += 1
            if _S['c']['record_fail'] <= 5:
                _log('record failed (%s: %s), key kept eager' % (type(ex).__name__, str(ex)[:200]))
            torch.cuda.synchronize()
        cur.wait_stream(st)
        if has:                                           # later layers this step read the phase-1 values in the statics
            src._topk_ragged_cache = dict(statics) if src is self else dict(before)
            if src is not self:
                src._topk_ragged_cache.update(statics)
        if not ok:
            return None
        if DEBUG and _S['ndiff'] < DEBUG:
            _diff(self, key)
        e = _Entry()
        e.graph = g; e.reset = src is self; e.after = statics; e.keep = args
        ents[key] = e
        _S['c']['record'] += 1; _S['t'] += time.time() - t0
        if _S['c']['record'] <= 3 or _S['c']['record'] % 100 == 0:
            _log('recorded %d graphs (%.1f s host), layer %s rows %d, pool %.0f MiB' % (_S['c']['record'], _S['t'],
                 getattr(self, 'prefix', '?'), args[0].shape[0], torch.cuda.memory_reserved() / 2**20))
        return None

    def _check(self, args, src, ents, key, e):
        out = args[7]
        got = out.clone()
        tk = getattr(self, 'topk_indices_buffer', None)
        tk_got = tk.clone() if tk is not None else None
        inner(self, *args)                                # eager recompute into the same buffers (idempotent writes)
        ok = torch.equal(got, out) and (tk is None or torch.equal(tk_got, tk))
        if src is not None:                               # point later layers back at the graph-owned top-k tensors
            if e.reset:
                src._topk_ragged_cache = dict(e.after)
            else:
                src._topk_ragged_cache.update(e.after)
        _S['c']['check_ok' if ok else 'check_bad'] += 1
        if not ok:
            ents.pop(key, None); _S['bad'].add((id(self), key))
            if _S['c']['check_bad'] <= 10:
                _log('CHECK MISMATCH layer %s rows %d (entry dropped, eager result kept)' % (getattr(self, 'prefix', '?'), args[0].shape[0]))

    def _periodic():
        c = _S['c']
        if c['replay'] % 20000 == 0:
            _log('replay %d record %d evict %d fail %d eager(other %d prefill %d short %d bad %d) check ok %d bad %d digests %d' % (
                c['replay'], c['record'], c['evict'], c['record_fail'], c['eager_other'], c['eager_prefill'], c['eager_short'], c['eager_bad'],
                c['check_ok'], c['check_bad'], len(_S['digs'])))

    run._kp_ar = True
    run.__wrapped__ = inner
    cls._sparse_indexer_and_attn = eager_break_during_capture(run)
    _log('installed: decode attention graph replay (maxrows %d, entries/layer %d, check %d every %d)' % (MAXROWS, MAXENT, CHECK, CHECK_EVERY))
