"""Tie-stable decode top-k for the sparse indexer. Default OFF: DSV4_KP_TOPK_STABLE=1.

torch.ops._C.top_k_per_row_decode (csrc/libtorch_stable/sampler.cu) breaks exact ties at the k-th score by thread/atomic
arrival order, so which tied columns are kept can depend on the launch shape (1 row per request in an eager reference vs
4 verify rows with DSpark) - harmless at index_topk 512 here, but at 2048 a tie at the cut is likely (j16ks5: 1 of 2
teacher-forced prompts not bitwise). After the native call, every full row (k valid indices) is rewritten to the canonical
set: all columns with score > v_k plus the LOWEST-numbered columns with score == v_k (v_k = k-th largest score; same rule as
vLLM #67044 / rdna_extras 2cd3e7fc4), returned in ascending column order. Row ends follow the native kernel exactly
(seqLens 2-D: seq_len; 1-D: seq_len - next_n + j + 1). Rows with fewer than k valid columns are left as the kernel wrote them.
Graph-capture safe: fixed shapes, no host reads.
"""
import functools
import importlib.abc
import json
import os
import sys

MODULE = 'vllm.v1.attention.ops.rocm_aiter_mla_sparse'

FLAG = 'DSV4_KP_TOPK_STABLE'
_state = dict(installed=False, calls=0)


def _marker(force=False):
    n = _state['calls']
    if force or n in (1, 10, 100, 1000) or n % 50000 == 0:
        try:
            with open(os.path.join(os.environ['ARM_OUT'], 'kp-topk-stable-marker-pid%d.json' % os.getpid()), 'w') as s:
                json.dump(dict(flag=FLAG, **_state), s)
        except Exception:
            pass


def canonicalize_(logits, next_n, seq_lens, indices, num_rows, topk):
    import torch
    rows = int(num_rows)
    k = int(topk)
    if rows == 0:
        return
    lg = logits[:rows]
    idx = indices[:rows, :k]
    cols = lg.shape[1]
    device = lg.device
    r = torch.arange(rows, device=device)
    if seq_lens.dim() == 2:
        ends = seq_lens.reshape(-1)[:rows].to(torch.int64).clamp(min=0)
    else:
        nn = int(next_n)
        ends = (seq_lens.to(torch.int64)[r // nn] - nn + (r % nn) + 1).clamp(min=0)
    ends = ends.clamp(max=cols)
    full = ends > k  # only rows that had to truncate can have a tie at the cut
    valid = idx >= 0
    picked = lg.gather(1, idx.clamp(min=0).to(torch.int64)).float()
    picked = torch.where(valid, picked, torch.full_like(picked, float('inf')))
    vk = picked.min(dim=1).values  # k-th largest among the selected = the cut value
    col = torch.arange(cols, device=device)
    inrow = col[None, :] < ends[:, None]
    lf = lg.float()
    gt = (lf > vk[:, None]) & inrow
    eq = (lf == vk[:, None]) & inrow
    need = k - gt.sum(dim=1, keepdim=True)
    chosen = gt | (eq & (eq.to(torch.int32).cumsum(dim=1) <= need))
    key = torch.where(chosen, (cols - col)[None, :].expand(rows, cols), torch.zeros((), dtype=torch.int64, device=device))
    top = key.topk(k, dim=1).values  # largest keys = lowest chosen columns, descending key = ascending column
    canon = (cols - top).to(indices.dtype)
    ok = full & valid.all(dim=1)
    idx.copy_(torch.where(ok[:, None], canon, idx))


def _patch():
    import torch
    original = torch.ops._C.top_k_per_row_decode
    if getattr(original, '_kp_topk_stable', False):
        return

    def stable(logits, next_n, seq_lens, indices, num_rows, stride0, stride1, topk):
        original(logits, next_n, seq_lens, indices, num_rows, stride0, stride1, topk)
        if stride1 == 1 and logits.dim() == 2:
            canonicalize_(logits, next_n, seq_lens, indices, num_rows, topk)
            _state['calls'] += 1
            _marker()

    stable._kp_topk_stable = True
    setattr(torch.ops._C, 'top_k_per_row_decode', stable)
    _state['installed'] = getattr(torch.ops._C.top_k_per_row_decode, '_kp_topk_stable', False)
    _marker(force=True)


def install():
    """Patch once the indexer module is imported (vllm._C is loaded by then)."""
    if os.environ.get(FLAG) != '1':
        return
    previous = tuple(sys.meta_path)

    class Loader(importlib.abc.Loader):
        def __init__(self, original):
            self.original = original

        def create_module(self, spec):
            return self.original.create_module(spec)

        def exec_module(self, module):
            self.original.exec_module(module)
            _patch()

    class Finder(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path, target=None):
            if fullname != MODULE:
                return None
            for finder in previous:
                method = getattr(finder, 'find_spec', None)
                spec = method(fullname, path, target) if method else None
                if spec is not None:
                    spec.loader = Loader(spec.loader)
                    return spec
            return None

    sys.meta_path.insert(0, Finder())
    if MODULE in sys.modules:
        _patch()
