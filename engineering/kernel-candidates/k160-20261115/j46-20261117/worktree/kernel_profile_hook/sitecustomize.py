"""Preserve the validated baseline hook and add opt-in diagnostic spans."""
import importlib.abc
import os
import runpy
import sys

runpy.run_path('/opt/deepseek-v41/archive/codex-bench/artifacts/dsv4-perf-20261023/hook/sitecustomize.py')

if os.environ.get('DSV4_KERNEL_PROFILE_DIR'):
    from kernel_profile import install

    targets = {
        'vllm.v1.worker.gpu.model_runner',
        'vllm.v1.worker.gpu.spec_decode.dspark.speculator',
        'vllm.model_executor.layers.sparse_attn_indexer',
        'vllm.models.deepseek_v4.amd.rocm',
        'vllm.models.deepseek_v4.amd.rdna.attention',
        'vllm.distributed.parallel_state',
        'vllm.v1.worker.gpu.cudagraph_utils',
    }
    original_finders = list(sys.meta_path)

    class Loader(importlib.abc.Loader):
        def __init__(self, original):
            self.original = original

        def create_module(self, spec):
            return self.original.create_module(spec)

        def exec_module(self, module):
            self.original.exec_module(module)
            install(module)

    class Finder(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path, target=None):
            if fullname not in targets:
                return None
            # Delegate through the original chain, including the baseline hook.
            for finder in original_finders:
                method = getattr(finder, 'find_spec', None)
                spec = method(fullname, path, target) if method else None
                if spec is not None:
                    spec.loader = Loader(spec.loader)
                    return spec

    sys.meta_path.insert(0, Finder())
