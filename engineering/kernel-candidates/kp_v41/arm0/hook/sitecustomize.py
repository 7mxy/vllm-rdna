"""V4.1 arm0 hook chain: RCCL-free TP all_gather (kp_v41_gather) + Engram page-cache backend (kp_v41_engram_pc).
Installed as post-import hooks so nothing imports vllm early."""
import importlib.abc, os, sys
import faulthandler as _fh, signal as _sig
try:
    _fh.register(_sig.SIGUSR1, all_threads=True)
except Exception:
    pass
sys.path.insert(0, '/opt/deepseek-v41/kernels/kp_v41')
sys.path.insert(0, '/opt/deepseek-v41/kernels/kp_a2a')
if os.environ.get('DSV4_KP_HOSTPROF') == '1':
    try:
        __import__('kp_v41_hostprof').install()
    except Exception as _e:
        sys.stderr.write('[kp-v41-hostprof] install failed %r\n' % (_e,))
_HOOKS = {}
if os.environ.get('DSV4_KP_AG') == 'a2a' or os.environ.get('DSV4_KP_V41_GRED') == '1':
    def _ps_hook(m):
        if os.environ.get('DSV4_KP_AG') == 'a2a':
            __import__('kp_v41_gather').install()
        if os.environ.get('DSV4_KP_V41_GRED') == '1':
            __import__('kp_v41_reduce').install()
    _HOOKS['vllm.distributed.parallel_state'] = _ps_hook
if os.environ.get('DSV4_KP_ENGRAM_PC') == '1':
    _HOOKS['vllm.models.deepseek_v41.common.engram' if os.environ.get('DSV4_KP_VLLM034') == '1' else 'vllm.models.deepseek_v41.nvidia.engram'] = (lambda m: __import__('kp_v41_engram_iq4').install()) if os.environ.get('DSV4_KP_ENGRAM_IQ4') else (lambda m: __import__('kp_v41_engram_pc').install())
if os.environ.get('DSV4_KP_V41_RDNA_DECODE') == '1':
    def _rocm41_hook(m):
        __import__('kp_v41_rdna_decode').patch(m)
        if os.environ.get('DSV4_KP_NOSYNC', '1') == '1':
            __import__('kp_v41_rocm_nosync').patch(m)
        if os.environ.get('DSV4_KP_COMPMM') == '1':
            __import__('kp_v41_compmm').install_rocm(m)
    _HOOKS['vllm.models.deepseek_v41.amd.rocm'] = _rocm41_hook
if os.environ.get('DSV4_KP_HOTCOLD') == '1' or os.environ.get('DSV4_KP_MOE_HIST'):
    _HOOKS['vllm.model_executor.layers.fused_moe.experts.rdna2_mxfp4_moe'] = lambda m: __import__('kp_v41_hotcold').install()
if os.environ.get('DSV4_KP_KEEP_HOST', '1') == '1':
    _HOOKS['vllm.model_executor.layers.quantization.mxfp4'] = lambda m: __import__('kp_v41_hotcold').install_convert_keep_host()
if os.environ.get('DSV4_KP_PINPOOL') == '1':
    _HOOKS['vllm.model_executor.offloader.uva'] = lambda m: __import__('kp_v41_pinpool').install()
if os.environ.get('DSV4_KP_GEMV') == '1':
    _HOOKS['vllm.model_executor.layers.linear'] = lambda m: __import__('kp_v41_gemv').install()
if os.environ.get('DSV4_KP_TOPK_FALLBACK') == '1':
    _HOOKS['vllm.model_executor.kernels.attention.dsa.candidate_blocks'] = lambda m: __import__('kp_v41_topk_fallback').install()
if os.environ.get('DSV4_KP_IQ') == '1':
    _HOOKS['vllm.model_executor.model_loader.weight_utils'] = lambda m: __import__('kp_v41_iq').install_iterator_filter()
    _HOOKS['vllm.model_executor.layers.quantization.mxfp4'] = lambda m: __import__('kp_v41_iq').install_method()
    _HOOKS['vllm.model_executor.layers.fused_moe.experts.rdna2_mxfp4_moe'] = lambda m: __import__('kp_v41_iq').install_apply()
if os.environ.get('DSV4_KP_IDXCAP') or os.environ.get('DSV4_KP_IDXFIX') == '1':
    def _rams_hook(m):
        if os.environ.get('DSV4_KP_IDXFIX') == '1':
            __import__('kp_v41_idxfix').install(m)
        if os.environ.get('DSV4_KP_IDXCAP'):
            __import__('kp_v41_idxcap').install(m)
    _HOOKS['vllm.v1.attention.ops.rocm_aiter_mla_sparse'] = _rams_hook
if os.environ.get('DSV4_KP_COMPMM') == '1':
    _HOOKS['vllm.models.deepseek_v41.attention'] = lambda m: __import__('kp_v41_compmm').install_attention(m)
    if os.environ.get('DSV4_KP_VLLM034') == '1':
        _HOOKS['vllm.models.deepseek_v4.compressor'] = lambda m: __import__('kp_v41_compmm').install_compressor(m)
if os.environ.get('DSV4_KP_GEMV_GATE') == '1':
    _HOOKS['vllm.model_executor.layers.fused_moe.router.gate_linear'] = lambda m: __import__('kp_v41_gemv').install_gate(m)
if os.environ.get('DSV4_KP_PREFILL_CHUNK_REQS'):
    # prefill gather workspace = PREFILL_CHUNK_SIZE x (max_model_len/ratio + window + MNBT) x 512 bf16, reserved at max length;
    # fewer requests per prefill chunk shrinks it (more KV pool at long max_model_len).
    def _pcs_hook(m, _prev=_HOOKS.get('vllm.models.deepseek_v41.attention')):
        if _prev:
            _prev(m)
        n = int(os.environ['DSV4_KP_PREFILL_CHUNK_REQS'])
        for _name in dir(m):
            _c = getattr(m, _name)
            if isinstance(_c, type) and 'PREFILL_CHUNK_SIZE' in vars(_c):
                _c.PREFILL_CHUNK_SIZE = n
                sys.stderr.write('[kp-v41] %s.PREFILL_CHUNK_SIZE -> %d\n' % (_name, n))
    _HOOKS['vllm.models.deepseek_v41.attention'] = _pcs_hook
if os.environ.get('DSV4_KP_REPLAY_WINDOW'):
    _HOOKS['vllm.models.deepseek_v41.decoder_replay_layers'] = lambda m: __import__('kp_v41_replay').install(m)
if int(os.environ.get('DSV4_KP_IQ_LRU', '0') or 0) > 0:
    _prev_lru = _HOOKS.get('vllm.v1.worker.gpu.model_runner')
    _HOOKS['vllm.v1.worker.gpu.model_runner'] = lambda m: (_prev_lru(m) if _prev_lru else None, __import__('kp_v41_iqcache').install(m))
if os.environ.get('DSV4_KP_MODTIME') == '1':
    _prev_mt = _HOOKS.get('vllm.models.deepseek_v41.amd.model')
    _HOOKS['vllm.models.deepseek_v41.amd.model'] = lambda m: (_prev_mt(m) if _prev_mt else None, __import__('kp_v41_modtime').install(m))
if os.environ.get('DSV4_KP_LAYERDUMP'):
    _prev_amd = _HOOKS.get('vllm.models.deepseek_v41.amd.model')
    _HOOKS['vllm.models.deepseek_v41.amd.model'] = lambda m: (_prev_amd(m) if _prev_amd else None, __import__('kp_v41_layerdump').install(m))
if os.environ.get('DSV4_KP_DSPARK_DUMP'):
    _prev_dd = _HOOKS.get('vllm.models.deepseek_v41.amd.model')
    _HOOKS['vllm.models.deepseek_v41.amd.model'] = lambda m: (_prev_dd(m) if _prev_dd else None, __import__('kp_v41_dspark_dump').install(m))
if os.environ.get('DSV4_KP_DSPARK_PROBE'):
    _prev_dp = _HOOKS.get('vllm.models.deepseek_v41.amd.dspark')
    _HOOKS['vllm.models.deepseek_v41.amd.dspark'] = lambda m: (_prev_dp(m) if _prev_dp else None, __import__('kp_v41_dspark_probe').install(m))
if os.environ.get('DSV4_KP_DSPARK_FT'):
    _prev_ft = _HOOKS.get('vllm.models.deepseek_v41.amd.dspark')
    _HOOKS['vllm.models.deepseek_v41.amd.dspark'] = lambda m: (_prev_ft(m) if _prev_ft else None, __import__('kp_v41_dspark_ft').install(m))
if os.environ.get('DSV4_KP_MOE_INTROSPECT') == '1':
    _prev_mi = _HOOKS.get('vllm.model_executor.layers.fused_moe.runner.moe_runner')
    _HOOKS['vllm.model_executor.layers.fused_moe.runner.moe_runner'] = lambda m: (_prev_mi(m) if _prev_mi else None, __import__('kp_v41_moe_introspect').install(m))
if os.environ.get('DSV4_KP_LOGPROB_TRITON') == '1':
    def _lp_hook(m):
        m._ON_RDNA2 = False
        sys.stderr.write('[kp-v41] sample.logprob: RDNA2 HIP logprob kernels disabled (Triton path)\n'); sys.stderr.flush()
    _HOOKS['vllm.v1.worker.gpu.sample.logprob'] = _lp_hook
if int(os.environ.get('DSV4_KP_SLICE_ROWS', '0') or 0) > 0:
    # superchunk prefill: dense ops on prod-sized row slices (kp_v41_slice); chained after gemv's hooks so slicing is outermost
    def _chain(name, fn):
        prev = _HOOKS.get(name)
        _HOOKS[name] = lambda m, _p=prev, _f=fn: (_p(m) if _p else None, _f(m))
    _chain('vllm.model_executor.layers.linear', lambda m: __import__('kp_v41_slice').install_linear())
    _chain('vllm.model_executor.layers.fused_moe.router.gate_linear', lambda m: __import__('kp_v41_slice').install_gate(m))
    _chain('vllm.model_executor.layers.mhc', lambda m: __import__('kp_v41_slice').install_mhc(m))
if os.environ.get('DSV4_KP_DENSE_FP32') == '1':
    # opt-in, NOT bit-exact: fp32-widened prefill GEMM (kp_v41_dense32), chained after gemv (and slicing) so it sees row slices
    _prev_d32 = _HOOKS.get('vllm.model_executor.layers.linear')
    _HOOKS['vllm.model_executor.layers.linear'] = lambda m, _p=_prev_d32: (_p(m) if _p else None, __import__('kp_v41_dense32').install_linear())
if os.environ.get('DSV4_KP_POSDUMP'):
    _prev_pd = _HOOKS.get('vllm.models.deepseek_v41.amd.model')
    _HOOKS['vllm.models.deepseek_v41.amd.model'] = lambda m: (_prev_pd(m) if _prev_pd else None, __import__('kp_v41_posdump').install(m))
if os.environ.get('DSV4_KP_PREFIX_ALIGN'):
    _prev_pa = _HOOKS.get('vllm.v1.core.kv_cache_manager')
    _HOOKS['vllm.v1.core.kv_cache_manager'] = lambda m: (_prev_pa(m) if _prev_pa else None, __import__('kp_v41_prefix_align').install(m))
if os.environ.get('DSV4_KP_SWA_CKPT'):
    _prev_sc = _HOOKS.get('vllm.v1.core.single_type_kv_cache_manager')
    _HOOKS['vllm.v1.core.single_type_kv_cache_manager'] = lambda m: (_prev_sc(m) if _prev_sc else None, __import__('kp_v41_swa_ckpt').install(m))
if os.environ.get('DSV4_KP_MEMPROF'):
    _prev_mp = _HOOKS.get('vllm.v1.worker.gpu.model_runner')
    _HOOKS['vllm.v1.worker.gpu.model_runner'] = lambda m: (_prev_mp(m) if _prev_mp else None, __import__('kp_v41_memprof').install(m))
if os.environ.get('DSV4_KP_TRIM_CACHE'):
    _prev_tc = _HOOKS.get('vllm.v1.worker.gpu.model_runner')
    _HOOKS['vllm.v1.worker.gpu.model_runner'] = lambda m: (_prev_tc(m) if _prev_tc else None, __import__('kp_v41_trimcache').install(m))
if os.environ.get('DSV4_KP_LOOKAHEAD_PROBE'):
    _prev_lp = _HOOKS.get('vllm.models.deepseek_v4.amd.model')
    _HOOKS['vllm.models.deepseek_v4.amd.model'] = lambda m: (_prev_lp(m) if _prev_lp else None, __import__('kp_v41_lookahead_probe').install(m))
    _prev_lr = _HOOKS.get('vllm.v1.worker.gpu.model_runner')
    _HOOKS['vllm.v1.worker.gpu.model_runner'] = lambda m: (_prev_lr(m) if _prev_lr else None, __import__('kp_v41_lookahead_probe').install_runner(m))
if os.environ.get('DSV4_KP_ATTNKEY_PROBE'):
    _prev_ak = _HOOKS.get('vllm.models.deepseek_v41.amd.rocm')
    _HOOKS['vllm.models.deepseek_v41.amd.rocm'] = lambda m: (_prev_ak(m) if _prev_ak else None, __import__('kp_v41_attnkey_probe').install(m))
if os.environ.get('DSV4_KP_IQ_EARLY'):
    _prev_ea = _HOOKS.get('vllm.models.deepseek_v4.amd.model')
    _HOOKS['vllm.models.deepseek_v4.amd.model'] = lambda m: (_prev_ea(m) if _prev_ea else None, __import__('kp_v41_early').install(m))
if os.environ.get('DSV4_KP_ATTN_REPLAY') == '1':
    _prev_ar = _HOOKS.get('vllm.models.deepseek_v41.attention')
    _HOOKS['vllm.models.deepseek_v41.attention'] = lambda m: (_prev_ar(m) if _prev_ar else None, __import__('kp_v41_attn_replay').install(m))
if os.environ.get('DSV4_KP_OPTRACE') == '1':
    _prev_ot = _HOOKS.get('vllm.models.deepseek_v41.amd.model')
    _HOOKS['vllm.models.deepseek_v41.amd.model'] = lambda m: (_prev_ot(m) if _prev_ot else None, __import__('kp_v41_optrace').install(m))
# 2026-12-11 (Claude, next-model readiness, off by default): DSV4_KP_MODEL_PKG=deepseek_v42 also installs every
# vllm.models.deepseek_v41.* hook on the same submodule of the new package. Hooks that import deepseek_v41 modules by
# name internally still need porting (see /opt/deepseek-v41/archive/dsv41-next/README.md).
_pkg = os.environ.get('DSV4_KP_MODEL_PKG')
if _pkg and _pkg != 'deepseek_v41':
    for _k in [k for k in _HOOKS if k.startswith('vllm.models.deepseek_v41.')]:
        _HOOKS.setdefault('vllm.models.%s.' % _pkg + _k[len('vllm.models.deepseek_v41.'):], _HOOKS[_k])
if _HOOKS:
    _prev = tuple(sys.meta_path)

    class _Loader(importlib.abc.Loader):
        def __init__(self, orig, name): self.orig, self.name = orig, name
        def create_module(self, spec): return self.orig.create_module(spec)
        def exec_module(self, module):
            self.orig.exec_module(module)
            _HOOKS[self.name](module)

    class _Finder(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path, target=None):
            if fullname not in _HOOKS:
                return None
            for f in _prev:
                fs = getattr(f, 'find_spec', None)
                spec = fs(fullname, path, target) if fs else None
                if spec is not None:
                    spec.loader = _Loader(spec.loader, fullname)
                    return spec
            return None
    sys.meta_path.insert(0, _Finder())
