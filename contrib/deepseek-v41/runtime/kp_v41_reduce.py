"""RCCL-free ordered TP all-reduce for V4.1 (arm-only, DSV4_KP_V41_GRED=1).

Profile 2026-11-19 (B2 config, 12-token decode, rank 0): ncclDevKernel_Generic (vllm::all_reduce via RCCL, P2P off) =
3.2 s of 8.0 s GPU time, ~3.3 ms per call. Prod V4 replaced this with kp_gred: one GPU kernel per call that stores this
rank's partial into a host-registered slot, waits on the peers' ready flags and forms ((r0 + r1) + r2) + r3 in the value
dtype (bf16: fp32 add + RNE per step), graph-safe, no host involvement. Reused here read-only from prod-j30
(kp_shm_reduce.GpuExchange + kp_gred_g2.so, sha-checked). The rank-ordered sum differs in bits from RCCL's ring order,
so this is a new (canonical, deterministic) reference, not bit-equal to runs without it.

Scope: TP group, world 4, CUDA, bf16/fp32, nbytes % 16 == 0 and <= slot (DSV4_KP_V41_GRED_SLOT_MIB, default 24).
Everything else keeps the original path. DSV4_KP_V41_GRED_SELFCHECK=N: first N eager calls compared bitwise with a CPU
ordered sum of the gloo-gathered partials (fail closed)."""
import os, sys
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
_S = dict(calls=0, fallback=0, checked=0, ex=None)


def _log(m):
    sys.stderr.write('[kp-v41-gred] %s\n' % m); sys.stderr.flush()


def get_exchange(group, slot):
    if _S['ex'] is None:
        import kp_shm_reduce as K
        rank = group.rank_in_group
        key = os.environ.get('KP_A2A_KEY') or os.getppid()
        _S['ex'] = K.GpuExchange('/dev/shm/kp-v41-gred-%s' % key, rank, slot, create=(rank == 0))
        _log('rank%d GpuExchange up (slot %d MiB)' % (rank, slot >> 20))
        if os.environ.get('DSV4_KP_GRED_FUSED') == '1':
            _fuse(_S['ex'], rank)
    return _S['ex']


FUSED_LIBRARY = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'kp_gred_fused.so')  # build kernels/gred/kp_gred_fused.cu (gf3)
FUSED_SHA256 = None


def _fuse(ex, rank):
    """DSV4_KP_GRED_FUSED=1 (radiance-inspired kernel-count trim): same segment/seq/ready/done protocol and arithmetic,
    but publish+ready and sum+done each run as one kernel (last-block-done counter), 4 -> 2 launches per all-reduce.
    Interoperates with the 4-kernel kp_gred/kp_gather ops on the same exchange (they share seq and flags)."""
    import hashlib
    lib = os.environ.get('DSV4_KP_GRED_FUSED_LIB', FUSED_LIBRARY)
    with open(lib, 'rb') as f:
        if FUSED_SHA256 and lib == FUSED_LIBRARY and hashlib.sha256(f.read()).hexdigest() != FUSED_SHA256:
            raise RuntimeError('kp_v41_reduce: fused kp_gred library checksum mismatch')
    torch.ops.load_library(lib)
    ex.ctr = torch.zeros(2, dtype=torch.int32, device=ex.seq.device)

    def reduce(value):
        ex.calls += 1
        if ex.calls % 2048 == 0 and not torch.cuda.is_current_stream_capturing():
            if int(ex.err.item()):
                raise RuntimeError('kp_gred2: in-kernel wait timeout (err %d)' % int(ex.err.item()))
        return torch.ops.kp_gred2.reduce(value, ex.seg, ex.slot_bytes, ex.rank, ex.seq, ex.err, ex.ctr, ex.budget, ex.blocks)
    ex.reduce = reduce
    _log('rank%d fused 2-kernel reduce on (%s)' % (rank, os.path.basename(lib)))


def install():
    if os.environ.get('DSV4_KP_V41_GRED') != '1':
        return
    from vllm.distributed import parallel_state as ps
    GC = ps.GroupCoordinator
    inner = GC.all_reduce
    slot = int(os.environ.get('DSV4_KP_V41_GRED_SLOT_MIB', '24')) << 20
    left = [int(os.environ.get('DSV4_KP_V41_GRED_SELFCHECK', '8'))]

    def all_reduce(self, value):
        try:
            is_tp = self is ps.get_tp_group()
        except Exception:
            is_tp = False
        if is_tp and os.environ.get('DSV4_KP_DMA_AR') == '1':
            import kp_v41_dmaar as DA
            r = DA.maybe_reduce(self, value)
            if r is not None:
                if DA._S['checked'] < int(os.environ.get('DSV4_KP_DMA_AR_CHECK', '4')):
                    DA._S['checked'] += 1
                    os.environ['DSV4_KP_DMA_AR'] = '0'
                    try:
                        ref = all_reduce(self, value)
                    finally:
                        os.environ['DSV4_KP_DMA_AR'] = '1'
                    iv = torch.int16 if r.dtype == torch.bfloat16 else torch.int32
                    same = torch.equal(r.contiguous().view(-1).view(iv), ref.contiguous().view(-1).view(iv))
                    _log('rank%d dma all_reduce check #%d %s %s -> %s' % (self.rank_in_group, DA._S['checked'], tuple(value.shape), value.dtype,
                                                                           'EXACT' if same else 'MISMATCH'))
                    if not same:
                        raise RuntimeError('kp_v41_dmaar: DMA all-reduce != gred ordered reduce')
                return r
        nb = value.numel() * value.element_size()
        if (is_tp and self.world_size == 4 and value.is_cuda and value.dtype in (torch.bfloat16, torch.float32)
                and nb > slot and value.numel() > 0 and os.environ.get('DSV4_KP_V41_GRED_CHUNK', '1') == '1'):
            # Never fall back to RCCL for big values (RCCL + kp_gred co-existence hung prefill): reduce fixed row chunks,
            # each within the slot; per-element arithmetic is unchanged (same ordered 4-term sum).
            v2 = value.contiguous().view(-1, value.shape[-1])
            per = max(1, slot // (v2.shape[1] * v2.element_size()))
            if (per * v2.shape[1] * v2.element_size()) % 16 == 0:
                _S['chunked'] = _S.get('chunked', 0) + 1
                if _S['chunked'] in (1, 100):
                    _log('rank%d chunking all_reduce %s into %d-row pieces' % (self.rank_in_group, tuple(value.shape), per))
                return torch.cat([all_reduce(self, v2[i:i + per]) for i in range(0, v2.shape[0], per)], 0).view(value.shape)
        if (not is_tp or self.world_size != 4 or not value.is_cuda or value.dtype not in (torch.bfloat16, torch.float32)
                or nb % 16 or nb > slot or value.numel() == 0):
            _S['fallback'] += 1
            return inner(self, value)
        exchange = get_exchange(self, slot)
        shape = value.shape
        import kp_v41_commstream as CS
        v2 = value.contiguous().view(-1, shape[-1]) if value.dim() != 2 else value.contiguous()
        out = CS.run(lambda: exchange.reduce(v2)).view(shape)
        _S['calls'] += 1
        if left[0] > 0 and not torch.cuda.is_current_stream_capturing():
            left[0] -= 1
            import torch.distributed as dist
            loc = value.detach().contiguous().cpu()
            parts = [torch.empty_like(loc) for _ in range(4)]
            dist.all_gather(parts, loc, group=self.cpu_group)
            ref = parts[0].clone()
            for p in parts[1:]:
                ref.add_(p)
            same = torch.equal(ref.view(-1).view(torch.int16 if ref.dtype == torch.bfloat16 else torch.int32),
                               out.detach().cpu().contiguous().view(-1).view(torch.int16 if ref.dtype == torch.bfloat16 else torch.int32))
            _S['checked'] += 1
            _log('rank%d selfcheck #%d shape=%s %s -> %s' % (self.rank_in_group, _S['checked'], tuple(shape), value.dtype, 'EXACT' if same else 'MISMATCH'))
            if not same:
                raise RuntimeError('kp_v41_reduce: ordered GPU reduce != CPU ordered sum')
        return out
    GC.all_reduce = all_reduce
    _log('installed')
