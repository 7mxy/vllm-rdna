"""Route V4.1's compressor score GEMM (torch.mm(hidden bf16, fused_wkv_wgate.weight.T, out_dtype=fp32), one per compressed layer per step)
to kp_gemv for decode-sized inputs. Profile 2026-11-22 (E1, c1+DSpark): rocBLAS Cijk_..BBS..MT32x128 at M<=16 took ~0.86 ms per call
(~12 GB/s on a 10.5 MB weight), 218 calls -> 19% of decode GPU time. kp_gemv: same fp32-accumulate result (deterministic, different
summation order). Rewrites DeepseekV4Attention._run_parallel_input_projections and DeepseekV41ROCMAiterMLAAttention._forward_csa2_full
from source (same code, one call replaced). Env: DSV4_KP_COMPMM=1 (needs DSV4_KP_GEMV=1 so kp_gemv is loaded)."""
import inspect, os, sys, textwrap
import torch

_PAT = ("torch.mm(\n{i}    hidden_states,\n{i}    compressor.fused_wkv_wgate.weight.T,\n{i}    out_dtype=torch.float32,\n{i})")
_S = {'n': 0}


def _log(m):
    sys.stderr.write('[kp-v41-compmm] %s\n' % m); sys.stderr.flush()


def kp_mm_f32(x, w):
    rows = x.numel() // x.shape[-1]
    if 0 < rows <= int(os.environ.get('DSV4_KP_GEMV_MAX_ROWS', '8')) and x.dtype == torch.bfloat16 and w.dtype == torch.bfloat16 \
            and w.is_contiguous() and x.is_cuda:
        return torch.ops.kp_gemv.gemv(x.reshape(-1, x.shape[-1]).contiguous(), w, None, 1)
    return torch.mm(x, w.T, out_dtype=torch.float32)


def _rewrite(mod, cls, name):
    fn = getattr(cls, name)
    src = textwrap.dedent(inspect.getsource(fn))
    n = 0
    for ind in (' ' * 12, ' ' * 16, ' ' * 20, ' ' * 8):
        p = _PAT.format(i=ind)
        if p in src:
            n += src.count(p); src = src.replace(p, 'kp_mm_f32(hidden_states, compressor.fused_wkv_wgate.weight)')
    if not n:
        _log('%s.%s: pattern not found, unchanged' % (cls.__name__, name)); return
    g = dict(mod.__dict__); g['kp_mm_f32'] = kp_mm_f32
    ns = {}
    exec(compile(src, mod.__file__ + ':kp_compmm', 'exec'), g, ns)
    setattr(cls, name, ns[name])
    _log('%s.%s: %d compressor mm -> kp_gemv' % (cls.__name__, name, n))


def install_attention(mod):
    _rewrite(mod, mod.DeepseekV4Attention, '_run_parallel_input_projections')


def install_rocm(mod):
    _rewrite(mod, mod.DeepseekV41ROCMAiterMLAAttention, '_forward_csa2_full')


def install_compressor(mod):
    """vllm 0.34: the compressor KV-score GEMM moved into deepseek_v4.compressor.compressor_score_mm (called by
    DeepseekV4CompressorKVScoreLinear.forward via a module-global lookup). Upstream only fast-paths fp16; route bf16
    small-M through kp_gemv exactly as the 0.31 rewrite did."""
    orig = mod.compressor_score_mm
    if getattr(orig, '_kp', False):
        return

    def compressor_score_mm(x, weight):
        if x.dtype == torch.bfloat16 and weight.dtype == torch.bfloat16:
            return kp_mm_f32(x, weight)
        return orig(x, weight)
    compressor_score_mm._kp = True
    mod.compressor_score_mm = compressor_score_mm
    _log('deepseek_v4.compressor.compressor_score_mm -> kp_gemv for bf16 small-M')
