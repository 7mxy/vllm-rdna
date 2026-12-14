"""Allow prefill chunks above 512 rows in the graph-safe canonical TP reduce. Default OFF: DSV4_KP_MAX_ROWS=<n>.

The sealed hook (stagej_graph_install.py:64) sizes the canonical reduce's static buffers for 512 rows, so
--max-num-batched-tokens above 512 fails with "graph-safe canonical reduce expects decode rows <= max_rows".
This raises only the buffer size (4 x n x 4096 int32 + outputs, +~100 MiB at n=1024); the arithmetic is unchanged.
Motivation: SHM all-reduce costs ~3.2 ms fixed + ~0.16 ms/MiB, so fewer, larger reduces are cheaper per token.
"""
import functools
import importlib.abc
import os
import sys

FLAG = 'DSV4_KP_MAX_ROWS'
TARGET = 'stageh_canonical_tp'


def enabled():
    return os.environ.get(FLAG, '').isdigit() and int(os.environ[FLAG]) > 512


def install_module(module):
    original = module.Buffers.__init__
    if getattr(original, '_kp_rows', False):
        return
    rows = int(os.environ[FLAG])

    @functools.wraps(original)
    def init(self, device, world_size, columns, max_rows=module.CHUNK):
        original(self, device, world_size, columns, max_rows=max(max_rows, rows))

    init._kp_rows = True
    module.Buffers.__init__ = init


def install_import_hook():
    if not enabled():
        return
    previous = tuple(sys.meta_path)

    class Loader(importlib.abc.Loader):
        def __init__(self, original):
            self.original = original

        def create_module(self, spec):
            return self.original.create_module(spec)

        def exec_module(self, module):
            self.original.exec_module(module)
            install_module(module)

    class Finder(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path, target=None):
            if fullname != TARGET:
                return None
            for finder in previous:
                method = getattr(finder, 'find_spec', None)
                spec = method(fullname, path, target) if method else None
                if spec is not None:
                    spec.loader = Loader(spec.loader)
                    return spec
            return None

    sys.meta_path.insert(0, Finder())
    if TARGET in sys.modules:
        install_module(sys.modules[TARGET])
