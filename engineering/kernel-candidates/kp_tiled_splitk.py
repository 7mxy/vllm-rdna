"""Tiled deterministic split-K for large-token (prefill) MoE GEMMs. Default OFF.

Activation: DSV4_KP_TILED_SPLITK=1 (threshold DSV4_KP_TILED_TOKENS, default 64;
tile scratch DSV4_KP_TILE_BYTES, default 48 MiB).

Why: the batched split-K scratch is `K-chunks x sorted-slot-capacity x N` FP32
(1.02 GiB at a 512-token prefill chunk -> OOM at 59K, arm j16ah1), so production
J19 routes prefill through the streamed K-chunk reference, which per GEMM copies
every K slice of the local expert weights and does zeros+add over the full
routed output for each of 16/8 chunks.

What: call the SAME sealed `ordered` kernel pair (partial GEMM + ascending-K
ordered reduce) on consecutive slices ("tiles") of the sorted route blocks.
Every routed slot's row is produced by exactly one tile, with the same per-slot
kernel arithmetic and the same ascending-K FP32 add order, so the output is
bitwise identical to the un-tiled split-K (and therefore to the streamed K-chunk
reference, Stage B/D qualification). Only the scratch size changes.

Tile-local metadata: sorted_ids[b0*M:b1*M], expert_ids[b0:b1] and a tile-local
padded count clamp(padded - b0*M, 0) computed on device (no host sync).

Optional in-situ gate: DSV4_KP_TILED_SELFCHECK=<n> compares the first n large
calls per process bitwise against the streamed reference and records the result
in $ARM_OUT/kp-tiled-selfcheck-pid<pid>.json (mismatch raises).
"""
import functools
import importlib.abc
import json
import os
import sys

FLAG = 'DSV4_KP_TILED_SPLITK'
RUNNER = 'vllm.v1.worker.gpu.model_runner'
EXPERTS = 'vllm.model_executor.layers.fused_moe.experts.rdna2_mxfp4_moe'
K_CHUNK = 256
_state = dict(installed=False, calls=0, tiles=0, checked=0, mismatches=0, written=0)


def enabled():
    return os.environ.get(FLAG) == '1'


def plan(k, n, sorted_slots, block_m, tile_bytes):
    """Return (blocks_per_tile, [(b0, b1), ...]) covering all sorted blocks."""
    if k <= K_CHUNK or k % 128 or sorted_slots < block_m:
        raise ValueError('unsupported split-K shape')
    chunks = (k + K_CHUNK - 1) // K_CHUNK
    blocks = sorted_slots // block_m
    per = max(1, tile_bytes // (chunks * block_m * n * 4))
    return per, [(b0, min(b0 + per, blocks)) for b0 in range(0, blocks, per)]


def tiled(quantized_input, input_scales, out, w, w_scales, sorted_token_ids,
          expert_ids, num_tokens_post_padded, topk, block_size_m, tile_bytes):
    import torch
    from dsv4_splitk_loader import load_library
    load_library()
    op = torch.ops.dsv4_splitk_prototype.ordered
    k, n = quantized_input.shape[1], out.shape[1]
    per, tiles = plan(k, n, sorted_token_ids.numel(), block_size_m, tile_bytes)
    chunks = (k + K_CHUNK - 1) // K_CHUNK
    offsets = torch.arange(0, len(tiles) * per * block_size_m, per * block_size_m,
                           dtype=torch.int32, device=out.device)
    counts = (num_tokens_post_padded.reshape(1).to(torch.int32) - offsets).clamp_(min=0)
    workspace = None
    for index, (b0, b1) in enumerate(tiles):
        slots = (b1 - b0) * block_size_m
        if workspace is None or workspace.shape[1] != slots:
            workspace = None
            workspace = torch.empty((chunks, slots, n), dtype=torch.float32, device=out.device)
        op(quantized_input, input_scales, out, w, w_scales,
           sorted_token_ids[b0 * block_size_m:b1 * block_size_m], expert_ids[b0:b1],
           counts[index:index + 1], workspace, topk, block_size_m)
    _state['tiles'] += len(tiles)


def _marker(force=False):
    n = _state['calls']
    if force or n in (1, 10, 100) or n % 5000 == 0:
        try:
            path = os.path.join(os.environ['ARM_OUT'], 'kp-tiled-marker-pid%d.json' % os.getpid())
            with open(path, 'w') as stream:
                json.dump(dict(flag=FLAG, **_state), stream)
            _state['written'] += 1
        except Exception:
            pass


def _install():
    if _state['installed']:
        return
    experts = sys.modules.get(EXPERTS)
    if experts is None:
        return
    inner = experts._mxfp4_fp8_gemm_deterministic
    if getattr(inner, '_kp_tiled', False):
        _state['installed'] = True
        return
    threshold = int(os.environ.get('DSV4_KP_TILED_TOKENS', '64'))
    tile_bytes = int(os.environ.get('DSV4_KP_TILE_BYTES', str(48 * 1024**2)))
    selfcheck = int(os.environ.get('DSV4_KP_TILED_SELFCHECK', '0'))
    if os.environ.get('VLLM_DSV4_MOE_DETERMINISTIC_KCHUNK') != '1':
        raise RuntimeError('Tiled split-K requires the corrected K-chunk reference flag')

    def streamed(gemm, quantized_input, input_scales, out, w, w_scales, sorted_token_ids,
                 expert_ids, num_tokens_post_padded, topk, block_size_m, device):
        import torch
        for k0 in range(0, quantized_input.shape[1], K_CHUNK):
            k1 = min(k0 + K_CHUNK, quantized_input.shape[1])
            part = torch.zeros_like(out)
            gemm(quantized_input[:, k0:k1].contiguous(),
                 input_scales[:, k0 // 128:k1 // 128].contiguous(), part,
                 w[:, k0 // 8:k1 // 8, :].contiguous(),
                 w_scales[:, k0 // 32:k1 // 32, :].contiguous(),
                 torch.empty(0, device=device), sorted_token_ids, expert_ids,
                 num_tokens_post_padded, topk, block_size_m, False, 0)
            out.add_(part)

    @functools.wraps(inner)
    def helper(gemm, quantized_input, input_scales, out, w, w_scales,
               sorted_token_ids, expert_ids, num_tokens_post_padded,
               topk, block_size_m, device):
        if quantized_input.shape[0] <= threshold or quantized_input.shape[1] <= K_CHUNK:
            return inner(gemm, quantized_input, input_scales, out, w, w_scales,
                         sorted_token_ids, expert_ids, num_tokens_post_padded,
                         topk, block_size_m, device)
        import torch
        _state['calls'] += 1
        reference = None
        if _state['checked'] < selfcheck:
            reference = out.clone()
            streamed(gemm, quantized_input, input_scales, reference, w, w_scales, sorted_token_ids,
                     expert_ids, num_tokens_post_padded, topk, block_size_m, device)
        tiled(quantized_input, input_scales, out, w, w_scales, sorted_token_ids,
              expert_ids, num_tokens_post_padded, topk, block_size_m, tile_bytes)
        if reference is not None:
            _state['checked'] += 1
            same = bool(torch.equal(reference.view(torch.int32), out.view(torch.int32)))
            if not same:
                _state['mismatches'] += 1
            try:
                path = os.path.join(os.environ['ARM_OUT'], 'kp-tiled-selfcheck-pid%d.json' % os.getpid())
                with open(path, 'a') as stream:
                    stream.write(json.dumps(dict(n=_state['checked'], bitwise_equal=same,
                                                 rows=int(quantized_input.shape[0]), k=int(quantized_input.shape[1]),
                                                 n_out=int(out.shape[1]), slots=int(sorted_token_ids.numel()),
                                                 block_m=int(block_size_m), topk=int(topk),
                                                 nonzero=int(torch.count_nonzero(out).item()))) + '\n')
            except Exception:
                pass
            if not same:
                _marker(force=True)
                raise RuntimeError('Tiled split-K differs from the streamed K-chunk reference')
        _marker()

    helper._kp_tiled = True
    experts._mxfp4_fp8_gemm_deterministic = helper
    _state['installed'] = True


def install_module(module):
    if module.__name__ != RUNNER:
        return
    cls = module.GPUModelRunner
    original = cls.execute_model
    if getattr(original, '_kp_tiled_runner', False):
        return

    @functools.wraps(original)
    def execute(self, *args, **kwargs):
        if not _state['installed']:
            _install()
        return original(self, *args, **kwargs)

    execute._kp_tiled_runner = True
    cls.execute_model = execute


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
            if fullname != RUNNER:
                return None
            for finder in previous:
                method = getattr(finder, 'find_spec', None)
                spec = method(fullname, path, target) if method else None
                if spec is not None:
                    spec.loader = Loader(spec.loader)
                    return spec
            return None

    sys.meta_path.insert(0, Finder())
    if RUNNER in sys.modules:
        install_module(sys.modules[RUNNER])
