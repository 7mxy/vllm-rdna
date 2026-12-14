"""P2P all-reduce for V4.1 eager prefill-size TP reduces (lab, DSV4_KP_P2P_AR=1). Needs a kernel without the KFD fork storm
(7.3.x with the clean boot line); on 6.8 one fork() makes every call ~270 ms.

Uses the PR #222 rdna_ar two-shot kernel in canonical mode (VLLM_RDNA_AR_ARITH=canonical): every element is
((r0 + r1) + r2) + r3 in the value dtype with per-step rounding = kp_gred / kp_v41_dmaar bits (bitwise-verified on 4 GPUs,
eager + HIP graphs, 2026-12-02). Library: p2plib/build/kp_rdnaar.so (namespace kp_rdnaar), separate from vLLM's _rocm_C.
Eager only (callers keep graph-captured decode reduces on kp_gred, which is faster there). The caller (kp_v41_reduce) bitwise
self-checks the first DSV4_KP_DMA_AR_CHECK calls against the gred ordered reduce.
Env: DSV4_KP_P2P_AR=1, DSV4_KP_P2P_AR_MIN (bytes, default 3 MiB), DSV4_KP_P2P_AR_MAX_MIB (staging per rank, default 32)."""
import os, sys
import torch

LIB = os.environ.get('DSV4_KP_P2P_AR_LIB', '/opt/deepseek-v41/ar-opt/p2plib/build/kp_rdnaar.so')
_S = {'h': None, 'failed': False, 'calls': 0, 'max': 0}


def _log(m):
    sys.stderr.write('[kp-v41-p2par] %s\n' % m); sys.stderr.flush()


def _mem(tag, rank):
    f, t = torch.cuda.mem_get_info()
    _log('rank%d mem %s: used %.0f MiB, torch alloc %.0f / reserved %.0f / peak %.0f MiB' % (
        rank, tag, (t - f) / 2**20, torch.cuda.memory_allocated() / 2**20, torch.cuda.memory_reserved() / 2**20,
        torch.cuda.max_memory_allocated() / 2**20))


def _init(group):
    import torch.distributed as dist
    _mem('before init', group.rank_in_group)
    os.environ['VLLM_RDNA_AR_ARITH'] = 'canonical'
    os.environ.setdefault('VLLM_RDNA_AR_WAIT_MS', '60000')
    torch.ops.load_library(LIB)
    cg = group.cpu_group
    rank, world = group.rank_in_group, group.world_size
    dev = torch.cuda.current_device()
    max_bytes = int(os.environ.get('DSV4_KP_P2P_AR_MAX_MIB', '32')) << 20
    devs = [None] * world
    dist.all_gather_object(devs, int(dev), group=cg)
    names = [None] * world
    dist.all_gather_object(names, '/kp_rdnaar_%d' % os.getpid(), group=cg)
    packed, err = None, None
    for r in range(world):                       # ordered init, every rank runs every barrier
        if r == rank:
            try:
                packed = torch.ops.kp_rdnaar.init(rank, world, torch.tensor(devs, dtype=torch.int64), max_bytes, names[0], max_bytes)
            except Exception as e:
                err = repr(e)
        dist.barrier(group=cg)
    errs = [None] * world
    dist.all_gather_object(errs, err, group=cg)
    if any(errs):
        raise RuntimeError('p2par init failed: %s' % [e for e in errs if e][:1])
    raw = packed.numpy().tobytes()
    h = int.from_bytes(raw[:8], 'little', signed=True)
    hs = [None] * world
    dist.all_gather_object(hs, raw[8:], group=cg)
    torch.ops.kp_rdnaar.connect(h, torch.frombuffer(bytearray(b''.join(hs)), dtype=torch.uint8).view(world, -1).contiguous())
    dist.barrier(group=cg)
    _S['max'] = max_bytes
    _log('rank%d up: devices %s, staging %d MiB, canonical two-shot' % (rank, devs, max_bytes >> 20))
    _mem('after init', rank)
    return h


def maybe_reduce(group, value):
    """Return the reduced tensor, or None to fall back to the caller's path."""
    if os.environ.get('DSV4_KP_P2P_AR') != '1' or _S['failed'] or torch.cuda.is_current_stream_capturing():
        return None
    nb = value.numel() * value.element_size()
    if (nb < int(os.environ.get('DSV4_KP_P2P_AR_MIN', str(3 << 20))) or group.world_size != 4 or not value.is_cuda
            or value.dtype not in (torch.bfloat16, torch.float32) or not value.is_contiguous() or nb % 16):
        return None
    if _S['h'] is None:
        try:
            _S['h'] = _init(group)
        except Exception as e:
            _S['failed'] = True
            _log('disabled: %r' % e)
            return None
    if nb > _S['max'] or not torch.ops.kp_rdnaar.can(_S['h'], value):
        return None
    _S['calls'] += 1
    if _S['calls'] in (1, 10, 1000) or _S['calls'] % 20000 == 0:
        _log('rank%d call %d (%.1f MB)' % (group.rank_in_group, _S['calls'], nb / 1e6))
    out = torch.ops.kp_rdnaar.all_reduce(_S['h'], value)
    # in place only after the caller's first DSV4_KP_DMA_AR_CHECK bitwise self-checks (they re-reduce the original input)
    if os.environ.get('DSV4_KP_P2P_AR_INPLACE', '1') == '1' and _S['calls'] > int(os.environ.get('DSV4_KP_DMA_AR_CHECK', '4')):
        # same tensor lifetimes as the host reduce path (result in the input buffer): the fresh output is freed at once,
        # so the caching allocator does not fragment (12-03: ~1.7 GiB reserved-minus-allocated growth without this)
        value.copy_(out)
        del out
        out = value
    if _S['calls'] in (1, 2, 10, 100, 1000):
        _mem('after call %d' % _S['calls'], group.rank_in_group)
    return out
