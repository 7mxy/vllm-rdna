"""Passive effective-Python-env and installed-wrapper proof for the diagnostic.

Does not install or replace any numerical correction. /proc/environ can describe
the initial exec environment, not later Python setenv state, so snapshot inside
each worker after its actual model/correction imports instead.
"""
import functools
import hashlib
import importlib.abc
import importlib.util
import json
import os
from pathlib import Path
import sys
import types

PRIMARY = Path('/opt/deepseek-v41/host/projects/dsv4-fast-correct-dspark-20261104')
RUNNER = 'vllm.v1.worker.gpu.model_runner'


def _load_sealed(path):
    """Execute the sealed helper from its canonical path, independent of sys.path."""
    spec = importlib.util.spec_from_file_location('_sealed_splitk_' + path.stem, str(path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _stub():
    def stub(*args, **kwargs):
        return None
    return stub


def _sealed_native_decode():
    native = _load_sealed(PRIMARY / 'canonical_native_attention.py')
    module = types.SimpleNamespace(_hip_sparse_attn_decode=_stub())
    native.install(module)
    return module._hip_sparse_attn_decode


def _sealed_reduce_wrapper(installer, owner, attribute):
    reduction = _load_sealed(PRIMARY / 'canonical_moe_reduce.py')
    owner_object = types.SimpleNamespace(**{attribute: _stub()})
    module = types.SimpleNamespace(**{owner: owner_object})
    getattr(reduction, installer)(module)
    return getattr(getattr(module, owner), attribute)


def _effective_code_chain(function):
    """Code objects of the installed function and its functools.wraps chain.

    The diagnostic physical-KV capture hook legitimately installs its own
    wrapper on top of the canonical correction, so the canonical implementation
    is one level down in the __wrapped__ chain rather than the top attribute.
    """
    seen = set()
    current = function
    while callable(current) and id(current) not in seen:
        seen.add(id(current))
        code = getattr(current, '__code__', None)
        if code is not None:
            yield code
        current = getattr(current, '__wrapped__', None)


def attest():
    import torch
    sys.path.insert(0, str(PRIMARY))
    import correctness_runtime as contract
    flags = dict(contract.REQUIRED, VLLM_DSV4_MOE_DETERMINISTIC_SPLITK='1')
    wrong = {key: dict(expected=value, actual=os.environ.get(key))
             for key, value in flags.items() if os.environ.get(key) != value}
    if wrong:
        raise RuntimeError('Actual worker correction flags missing: ' + json.dumps(wrong))
    attention, model, group, experts = [sys.modules[name] for name in
        (contract.ATTENTION, contract.MODEL, contract.GROUP, contract.EXPERTS)]
    bindings = {
        'single_query_mla': (attention._hip_sparse_attn_decode,
                             PRIMARY / 'canonical_native_attention.py', _sealed_native_decode),
        'attention_tp': (attention.DeepseekV4RDNAAttention._o_proj,
                         PRIMARY / 'canonical_moe_reduce.py',
                         functools.partial(_sealed_reduce_wrapper, 'install_attention',
                                           'DeepseekV4RDNAAttention', '_o_proj')),
        'moe_tp': (model.DeepseekV4MoE.forward, PRIMARY / 'canonical_moe_reduce.py',
                   functools.partial(_sealed_reduce_wrapper, 'install_model',
                                     'DeepseekV4MoE', 'forward')),
        'rank_order_tp': (group.GroupCoordinator.all_reduce,
                          PRIMARY / 'canonical_moe_reduce.py',
                          functools.partial(_sealed_reduce_wrapper, 'install_group',
                                            'GroupCoordinator', 'all_reduce')),
        'kchunk': (experts._mxfp4_fp8_gemm_deterministic,
                   Path(experts.__file__).resolve(), None),
    }
    # The isolated run imports byte-identical copies of the sealed canonical
    # helpers from a worktree that precedes the primary checkout on sys.path,
    # and the diagnostic physical-KV capture hook installs its own wrapper above
    # the canonical one. A source-location or top-attribute check therefore
    # rejects a correct installation. Verify the semantic invariant instead: the
    # effective implementation chain contains the exact code object the sealed
    # helper installs, and for the module-level kchunk helper the live function
    # is defined in its own module file.
    for name, (function, expected, sealed) in bindings.items():
        if getattr(function, '__code__', None) is None:
            raise RuntimeError('Required installed correction missing: ' + name)
        if sealed is None:
            source = Path(function.__code__.co_filename).resolve()
            if not source.is_file() or source != Path(expected):
                raise RuntimeError('Required installed correction is not the sealed helper: ' + name)
            continue
        reference = sealed().__code__.replace(co_filename='')
        if not any(code.replace(co_filename='') == reference for code in _effective_code_chain(function)):
            raise RuntimeError('Required installed correction is not the sealed implementation: ' + name)
    contract.verify_kchunk_route(experts)
    mhc = sys.modules.get('mhc_fixed_partition')
    if mhc is None:
        raise RuntimeError('Fixed mHC module was not installed by the preserved hook')
    rank = torch.distributed.get_rank()
    if torch.distributed.get_world_size() != 4 or rank not in range(4):
        raise RuntimeError('Expected four TP workers')
    paths = {str(expected) for function, expected, sealed in bindings.values()}
    paths.update(str(Path(module.__file__).resolve()) for module in (attention, model, group, experts, mhc))
    paths.add(str(Path(__file__).resolve()))
    initial = dict(field.split('=', 1) for field in Path('/proc/self/environ').read_bytes().decode().split('\0') if '=' in field)
    packet = dict(schema=1, rank=rank, pid=os.getpid(), hooks=sorted(bindings),
        flags={key: os.environ[key] for key in flags},
        files={name: hashlib.sha256(Path(name).read_bytes()).hexdigest() for name in paths},
        proc_environment_disagreements={key: dict(effective=os.environ[key], initial_proc=initial.get(key))
                                       for key in flags if initial.get(key) != os.environ[key]})
    destination = Path(os.environ['SPLITK_WORKER_PROOF_DIR'])
    destination.mkdir(parents=True, exist_ok=True)
    with (destination / ('rank%d.json' % rank)).open('x') as stream:
        json.dump(packet, stream, indent=2)
    print('SPLITK_EFFECTIVE_CORRECTIONS_READY rank=%d pid=%d' % (rank, os.getpid()), flush=True)


def install(module):
    original = module.GPUModelRunner.load_model
    @functools.wraps(original)
    def load(*args, **kwargs):
        result = original(*args, **kwargs)
        attest()
        return result
    module.GPUModelRunner.load_model = load


def install_import_hook():
    previous = tuple(sys.meta_path)
    class Loader(importlib.abc.Loader):
        def __init__(self, original): self.original = original
        def create_module(self, spec): return self.original.create_module(spec)
        def exec_module(self, module):
            self.original.exec_module(module)
            install(module)
    class Finder(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path, target=None):
            if fullname != RUNNER: return None
            for finder in previous:
                method = getattr(finder, 'find_spec', None)
                spec = method(fullname, path, target) if method else None
                if spec is not None:
                    spec.loader = Loader(spec.loader)
                    return spec
            return None
    sys.meta_path.insert(0, Finder())
    if RUNNER in sys.modules: install(sys.modules[RUNNER])
