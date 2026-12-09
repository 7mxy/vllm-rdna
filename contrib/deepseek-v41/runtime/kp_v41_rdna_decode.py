"""Route V4.1 sparse-MLA decode to the gfx1030 HIP kernel V4 already uses (rocm_rdna2_sparse_attn_decode).
V4.1's amd/rocm.py calls rocm_sparse_attn_decode -> ragged Triton kernel whose bf16 tl.dot lowers to
llvm.amdgcn.fdot2.bf16.bf16, which gfx1030 cannot select (LLVM ERROR, worker abort). V4's rocm.py picks the
RDNA2 path when available; this does the same for V4.1. The mxfp8-fused output variant is not supported by the
HIP kernel -> fail closed (raise) instead of silently changing numerics. Env: DSV4_KP_V41_RDNA_DECODE=1."""
import os, sys


def _log(m):
    sys.stderr.write('[kp-v41-rdna-decode] %s\n' % m); sys.stderr.flush()


def patch(mod):
    from vllm.v1.attention.ops.rocm_rdna2_mla_sparse import is_available, rocm_rdna2_sparse_attn_decode
    orig = mod.rocm_sparse_attn_decode
    if not is_available():
        _log('rdna2 decode NOT available; leaving V4.1 decode unchanged'); return
    state = {'n': 0}

    def rocm_sparse_attn_decode(**kw):
        if kw.get('output_mxfp8') is not None:
            raise RuntimeError('kp_v41_rdna_decode: output_mxfp8 decode not supported by the gfx1030 HIP kernel')
        kw.pop('output_mxfp8', None)
        if state['n'] == 0:
            _log('first decode routed to rocm_rdna2_sparse_attn_decode')
        state['n'] += 1
        return rocm_rdna2_sparse_attn_decode(**kw)
    mod.rocm_sparse_attn_decode = rocm_sparse_attn_decode
    _log('installed')
