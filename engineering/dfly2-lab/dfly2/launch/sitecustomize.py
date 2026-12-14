"""Spawn-safe, in-memory overlay ahead of the frozen combo import hooks."""

import hashlib
from importlib.abc import MetaPathFinder
from importlib.machinery import ModuleSpec, PathFinder, SourceFileLoader
import os
from pathlib import Path
import sys
import traceback


RUNNER_NAME = 'vllm.v1.worker.gpu.model_runner'
_FROZEN_RUNNER_HOOK = None


class OverlayLoader(SourceFileLoader):
    def get_code(self, fullname):
        from runner_overlay import rewrite

        source = Path(self.path).read_bytes()
        if hashlib.sha256(source).hexdigest() != os.environ['DFLY2_RUNNER_SHA256']:
            raise ImportError('DFly2 runtime runner hash changed')
        return compile(rewrite(source.decode()), self.path, 'exec')

    def exec_module(self, module):
        super().exec_module(module)
        # Our finder preempts the frozen combo's own model_runner hook (the
        # iqcache/trimcache installers live there). Apply it explicitly so the
        # lab runner gets the same expert-cache hooks as production.
        if _FROZEN_RUNNER_HOOK is not None:
            _FROZEN_RUNNER_HOOK(module)
        if os.environ.get('DFLY2_ITER_PROF') == '1':
            # Opt-in target-verification span (iteration_prof.install_target).
            # The runner module is only importable now; the wrapper sits around
            # GPUModelRunner.execute_model, outside graph capture.
            import iteration_prof
            iteration_prof.install_target(module)


class OverlayFinder(MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname != RUNNER_NAME:
            return None
        spec = PathFinder.find_spec(fullname, path, target)
        if spec is None or spec.origin != os.environ['DFLY2_RUNNER_SOURCE']:
            raise ImportError(f'DFly2 found an unexpected runner: {spec}')
        spec.loader = OverlayLoader(fullname, spec.origin)
        return spec


class AngelInferenceFinder(MetaPathFinder):
    """Use pinned upstream inference modules without importing trainer registries."""

    packages = frozenset(('angelspec', 'angelspec.models', 'angelspec.models.draft',
                          'angelspec.models.ops', 'angelspec.utils'))

    def __init__(self, root):
        self.root = root

    def find_spec(self, fullname, path=None, target=None):
        if fullname not in self.packages:
            return None
        directory = self.root.joinpath(*fullname.split('.'))
        if not (directory / '__init__.py').is_file():
            raise ImportError(f'Missing pinned AngelSpec package {directory}')
        spec = ModuleSpec(fullname, loader=None, is_package=True)
        spec.submodule_search_locations = [str(directory)]
        return spec


class ChunkAttentionFinder(MetaPathFinder):
    """Patch the RDNA2 sparse-MLA decode entry once it is imported."""

    target = 'vllm.v1.attention.ops.rocm_rdna2_mla_sparse'

    def find_spec(self, fullname, path=None, target=None):
        if fullname != self.target:
            return None
        spec = PathFinder.find_spec(fullname, path, target)
        if spec is None:
            return None
        original = spec.loader

        class _Loader:
            def __init__(self, loader):
                self.loader = loader

            def create_module(self, spec):
                return self.loader.create_module(spec)

            def exec_module(self, module):
                self.loader.exec_module(module)
                import rdna2_attn_chunk
                rdna2_attn_chunk.install(module)

        spec.loader = _Loader(original)
        return spec


class NativeAttentionFinder(MetaPathFinder):
    """Patch the RDNA2 sparse-MLA decode entry to the native fixed-split op."""

    target = 'vllm.v1.attention.ops.rocm_rdna2_mla_sparse'

    def find_spec(self, fullname, path=None, target=None):
        if fullname != self.target:
            return None
        spec = PathFinder.find_spec(fullname, path, target)
        if spec is None:
            return None
        original = spec.loader

        class _Loader:
            def __init__(self, loader):
                self.loader = loader

            def create_module(self, spec):
                return self.loader.create_module(spec)

            def exec_module(self, module):
                self.loader.exec_module(module)
                import rdna2_attn_native
                rdna2_attn_native.install(module)

        spec.loader = _Loader(original)
        return spec


if os.environ.get('DFLY2_LAB') == '1' or os.environ.get('DFLY2_CONTROL') == '1':
    try:
        frozen = Path('/opt/deepseek-v41/frozen/c1hook/sitecustomize.py')
        exec(compile(frozen.read_bytes(), str(frozen), 'exec'))
        _FROZEN_RUNNER_HOOK = _HOOKS.get(RUNNER_NAME)
        if RUNNER_NAME in sys.modules:
            raise RuntimeError('runner loaded before DFly2 overlay installation')
        if any(n == 'angelspec' or n.startswith('angelspec.') for n in sys.modules):
            raise RuntimeError('AngelSpec loaded before inference namespace installation')
        sys.meta_path.insert(0, AngelInferenceFinder(Path(os.environ['DFLY2_ANGEL_CONFIG']).parents[2]))
        if os.environ.get('DFLY2_ATTN_NATIVE') == '1':
            sys.meta_path.insert(0, NativeAttentionFinder())
        elif os.environ.get('DFLY2_ATTN_CHUNK') == '1':
            sys.meta_path.insert(0, ChunkAttentionFinder())
        sys.meta_path.insert(0, OverlayFinder())
        if os.environ.get('DFLY2_ITER_PROF') == '1':
            # Opt-in full-iteration attribution (lab only). The lab modules are
            # torch-only, so the wrappers can be installed before vllm loads;
            # worker imports later resolve the same cached module objects.
            import iteration_prof
            iteration_prof.install()
    except BaseException:
        # Python normally suppresses sitecustomize failures, which could boot
        # a silently unmodified DSpark arm. Do not allow that fallback.
        traceback.print_exc()
        os._exit(78)
