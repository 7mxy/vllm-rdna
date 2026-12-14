"""Capture V4.1 indexer prefill tensors on the gfx10x ROCm path (rocm_aiter_mla_sparse.rocm_aiter_sparse_attn_indexer) for offline
reference checks (arm-only, DSV4_KP_IDXCAP=<dir>). Wraps module globals used inside that function:
  rocm_fp8_mqa_logits(q, (k_fp8, k_scale), weights, cu_ks, cu_ke)   -> inputs + raw logits
  _launch_aiter_top_k_per_row_prefill(kernel, logits, ks, ke, idx, T) -> logits at top-k time (post candidate mask) + topk
  _get_aiter_top_k_kernel: when it returns None (C++ op path), returns a shim that calls torch.ops._C.top_k_per_row_prefill so the
  launch wrapper sees it too (same op, same args).
On rank 0, the first DSV4_KP_IDXCAP_N (default 8) prefill calls whose context reaches DSV4_KP_IDXCAP_MINCTX tokens -> call<i>.pt
(one chunk visits the index layers in order 2,8,14,20,24,28,32,36)."""
import os, sys
import torch

_S = {'n': 0, 'cap': None}


def _log(m):
    sys.stderr.write('[kp-v41-idxcap] %s\n' % m); sys.stderr.flush()


def _rank():
    try:
        import torch.distributed as d
        return d.get_rank() if d.is_initialized() else 0
    except Exception:
        return 0


def install(mod):
    d = os.environ['DSV4_KP_IDXCAP']; os.makedirs(d, exist_ok=True)
    N = int(os.environ.get('DSV4_KP_IDXCAP_N', '8')); minctx = int(os.environ.get('DSV4_KP_IDXCAP_MINCTX', '1500'))
    orig_logits, orig_launch = mod.rocm_fp8_mqa_logits, mod._launch_aiter_top_k_per_row_prefill

    def logits_fn(q, kv, weights, cu_ks, cu_ke, *a, **k):
        out = orig_logits(q, kv, weights, cu_ks, cu_ke, *a, **k)
        _S['cap'] = None
        if _rank() == 0 and _S['n'] < N and not torch.cuda.is_current_stream_capturing() and int(cu_ke.max()) >= minctx:
            _S['cap'] = dict(q=q.detach().cpu(), k=kv[0].detach().cpu(), k_scale=kv[1].detach().cpu(), weights=weights.detach().cpu(),
                             cu_ks=cu_ks.detach().cpu(), cu_ke=cu_ke.detach().cpu(), logits_raw=out.detach().float().cpu(), q_scale=None, kw='')
        return out

    def save(logits, idx, T, how):
        c = _S['cap']
        if c is None:
            return
        c.update(logits_at_topk=logits.detach().float().cpu(), topk=idx.detach().cpu(), topk_tokens=int(T), topk_impl=how,
                 call=_S['n'], prefix='call%d' % _S['n'])
        p = os.path.join(d, 'call%d.pt' % _S['n']); torch.save(c, p); _S['n'] += 1; _S['cap'] = None
        _log('saved %s rows=%d ctx<=%d impl=%s' % (p, c['logits_raw'].shape[0], int(c['cu_ke'].max()), how))

    def launch(kernel, logits, ks, ke, idx, T):
        orig_launch(kernel, logits, ks, ke, idx, T)
        save(logits, idx, T, 'aiter:' + getattr(kernel, '__name__', str(kernel))[:60])

    real_c = torch.ops._C

    def c_topk(logits, ks, ke, idx, num_rows, s0, s1, T, *rest):
        r = real_c.top_k_per_row_prefill(logits, ks, ke, idx, num_rows, s0, s1, T, *rest)
        save(logits, idx, T, '_C.top_k_per_row_prefill')
        return r

    class _C:
        def __getattr__(self, n):
            return c_topk if n == 'top_k_per_row_prefill' else getattr(real_c, n)

    class _Ops:
        def __getattr__(self, n):
            return _C() if n == '_C' else getattr(torch.ops, n)

    class _Torch:
        def __getattr__(self, n):
            return _Ops() if n == 'ops' else getattr(torch, n)
    mod.torch = _Torch()   # only this module's global name; real torch untouched elsewhere

    mod.rocm_fp8_mqa_logits = logits_fn
    mod._launch_aiter_top_k_per_row_prefill = launch
    _log('installed on %s (N=%d, minctx=%d) -> %s' % (mod.__name__, N, minctx, d))
