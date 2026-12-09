"""V4.1 candidate-block top-k: the fused ROCm Triton kernel (_rocm_select_topk) fails to COMPILE for some small
specializations on this Triton (tl.topk -> "'dtype' object has no attribute 'numel'"), first seen with DSpark
speculative decode. On a compile error, fall back to the module's own non-ROCm path (torch.topk + _store_candidates_kernel)
for that specialization. Selected SET is the same; only tie order may differ. DSV4_KP_TOPK_FALLBACK=1."""
import os, sys
import torch
_S = dict(fallback=0, bad=set())


def _log(m):
    sys.stderr.write('[kp-v41-topk] %s\n' % m); sys.stderr.flush()


def install():
    if os.environ.get('DSV4_KP_TOPK_FALLBACK') != '1':
        return
    import importlib, triton
    M = importlib.import_module('vllm.model_executor.kernels.attention.dsa.candidate_blocks')
    orig = getattr(M, '_rocm_select_topk', None)
    if orig is None:   # vllm 0.34: no fused ROCm Triton top-k here (deep_select / torch.topk) -> nothing to wrap
        _log('no _rocm_select_topk in this vLLM; fallback not needed'); return
    if getattr(orig, '_kp', False):
        return

    def torch_path(scores, nblocks, topk_blocks, out):
        top = scores.topk(min(topk_blocks, nblocks), dim=-1)
        M._store_candidates_kernel[(scores.shape[0], triton.cdiv(topk_blocks, 256))](
            top.values, top.indices, out, *out.stride(), top.values.shape[1], topk_blocks, 256)

    def wrapped(scores, row_ks, row_ke, nblocks, topk_blocks, out, row_repeat, block_size):
        key = (triton.next_power_of_2(min(topk_blocks, nblocks)), scores.shape[0] < 256, row_ks is not None, row_repeat)
        if key not in _S['bad']:
            try:
                return orig(scores, row_ks, row_ke, nblocks, topk_blocks, out, row_repeat, block_size)
            except Exception as e:
                if 'CompilationError' not in type(e).__name__ and 'numel' not in str(e):
                    raise
                _S['bad'].add(key)
                _log('fused top-k failed to compile for %s -> torch.topk path (%s)' % (key, type(e).__name__))
        _S['fallback'] += 1
        return torch_path(scores, nblocks, topk_blocks, out)
    wrapped._kp = True
    M._rocm_select_topk = wrapped
    _log('installed')
