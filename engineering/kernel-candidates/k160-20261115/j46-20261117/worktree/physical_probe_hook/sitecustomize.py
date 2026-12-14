"""Baseline dense/mHC hooks plus diagnostic-only independent physical reads."""
import importlib.abc
import os
import runpy
import sys

runpy.run_path('/opt/deepseek-v41/archive/codex-bench/artifacts/dsv4-perf-20261023/hook/sitecustomize.py')

if os.environ.get('DSV4_PHYSICAL_KV_DIR'):
    original_finders = list(sys.meta_path)
    targets = {'vllm.v1.worker.gpu.model_runner', 'vllm.models.deepseek_v4.amd.rdna.attention'}
    if os.environ.get('DSV4_STAGE_DIR'):
        targets.add('vllm.models.deepseek_v4.amd.model')
    if os.environ.get('DSV4_CANONICAL_MOE_TP_REDUCE')=='1':
        targets.update({'vllm.models.deepseek_v4.amd.model', 'vllm.distributed.parallel_state'})
    if os.environ.get('DSV4_MOE_PROBE_DIR'):
        targets.add('vllm.model_executor.layers.fused_moe.experts.rdna2_mxfp4_moe')
    if os.environ.get('DSV4_MOE_SUBSTAGE_DIR'):
        targets.add('vllm.model_executor.layers.fused_moe.router.gate_linear')
        if os.environ.get('DSV4_MOE_COLLECTIVE_PROBE'):
            targets.add('vllm.distributed.parallel_state')

    class Loader(importlib.abc.Loader):
        def __init__(self, original):
            self.original = original

        def create_module(self, spec):
            return self.original.create_module(spec)

        def exec_module(self, module):
            self.original.exec_module(module)
            if module.__name__.endswith('.rdna2_mxfp4_moe'):
                from moe_native_probe import install
                install(module)
            elif module.__name__.endswith('.amd.model'):
                from target_stage_hook import install
                install(module)
            elif module.__name__.endswith(('.gate_linear','.parallel_state')):
                pass  # Router has only the optional MoE substage instrumentation.
            else:
                if module.__name__.endswith('.rdna.attention'):
                    from canonical_native_attention import install as install_partition
                    install_partition(module)
                    if os.environ.get('DSV4_STAGE_DIR'):
                        from target_stage_hook import install_attention
                        install_attention(module)
                from physical_kv_hook import install, install_runner
                (install_runner if module.__name__.endswith('.model_runner') else install)(module)
            if os.environ.get('DSV4_CANONICAL_MOE_TP_REDUCE')=='1':
                from canonical_moe_reduce import install_model,install_group,install_attention
                if module.__name__.endswith('.amd.model'):
                    install_model(module)
                elif module.__name__.endswith('.parallel_state'):
                    install_group(module)
                elif module.__name__.endswith('.rdna.attention'):
                    install_attention(module)
            if os.environ.get('DSV4_MOE_SUBSTAGE_DIR') and module.__name__.endswith(('.rdna2_mxfp4_moe','.gate_linear','.amd.model','.parallel_state')):
                from moe_substage_probe import install
                install(module)

    class Finder(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path, target=None):
            if fullname not in targets:
                return None
            for finder in original_finders:
                method = getattr(finder, 'find_spec', None)
                spec = method(fullname, path, target) if method else None
                if spec is not None:
                    spec.loader = Loader(spec.loader)
                    return spec

    sys.meta_path.insert(0, Finder())
