"""RCCL-free exact TP all_gather for V4.1 (and any model) on V620, via kp_a2a (host-shm, graph-safe, bitwise).

Why: stock RCCL all_gather_into_tensor on the gfx1030 TP group (P2P off) returns ~half the rows wrong,
deterministically (ShardQ root cause, 2026-11-14). V4.1 Engram calls tensor_model_parallel_all_gather at
common/engram.py:750 (dim=1), :985 (dim=0, SP), :996 (dim=1); sp_all_gather (amd/model.py, dspark.py) falls
back to the same path. All of them end in GroupCoordinator._all_gather_out_place, which this module replaces
for the TP group when DSV4_KP_AG=a2a.

Mechanism: kp_a2a.all_to_all(x) with x = `world` copies of the local bytes returns, in rank order, every
peer's bytes = an all-gather along a flat leading axis. We then reshape [world, *shape] -> concat on `dim`.
Constraints of kp_a2a: whole call <= slot bytes (48 MiB default), multiple of 16*world bytes -> pieces of
<= slot/world bytes (padded to 16). Pure data movement: no math, dtype-agnostic.

Env:
  DSV4_KP_AG=a2a            enable (default off -> no patch)
  DSV4_KP_AG_SELFCHECK=N    first N eager (non-capturing) calls are compared bitwise against a gloo host
                            gather over the group's cpu_group; mismatch raises (fail closed). Default 8.
  DSV4_KP_AG_LOG=1          log every call shape once per (shape,dtype,dim).
  DSV4_KP_RS_DETECT=N       also self-check the first N eager TP reduce_scatter calls against a host
                            float64 reduce (detect only; logs max abs diff, never changes results). Default 0.
Install: import kp_v41_gather; kp_v41_gather.install()  (from a sitecustomize in the arm dir, NOT prod dirs).
"""
import math
import os
import sys

import torch

_STATE = {'comm': {}, 'selfcheck_left': int(os.environ.get('DSV4_KP_AG_SELFCHECK', '8')),
          'direct_left': 8, 'direct_checked': 0,
          'rs_left': int(os.environ.get('DSV4_KP_RS_DETECT', '0')), 'seen': set(), 'calls': 0,
          'checked': 0, 'installed': False}
_GCREF = {}
_ERR_EVERY = max(1, int(os.environ.get('DSV4_KP_AG_ERRCHECK_EVERY', '64')))


def _log(msg):
    sys.stderr.write('[kp-v41-ag] %s\n' % msg)
    sys.stderr.flush()


def _comm_for(group):
    """kp_a2a comm keyed by the torch process group (shares the ShardQ cache if both are loaded)."""
    key = id(group)
    c = _STATE['comm'].get(key)
    if c is None:
        try:
            import kp_a2a_comm
        except ImportError:
            d = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'kp_a2a')
            if d not in sys.path:
                sys.path.insert(0, d)
            import kp_a2a_comm
        c = kp_a2a_comm.KpA2A.get(group)
        _STATE['comm'][key] = c
    return c


def flat_gather_pieces(flat_u8, world, slot_bytes, a2a):
    """flat_u8: contiguous 1-D uint8 [nbytes] (local). Returns [world, nbytes] uint8 = every rank's bytes in
    rank order. a2a(x) must implement kp_a2a all_to_all semantics on a 1-D tensor of world*piece bytes."""
    nbytes = flat_u8.numel()
    piece_max = (slot_bytes // world) // 16 * 16
    assert piece_max >= 16
    out = torch.empty((world, nbytes), dtype=torch.uint8, device=flat_u8.device)
    off = 0
    while off < nbytes:
        n = min(piece_max, nbytes - off)
        npad = (n + 15) // 16 * 16
        src = flat_u8[off:off + n]
        if npad != n:
            buf = torch.zeros(npad, dtype=torch.uint8, device=flat_u8.device)
            buf[:n].copy_(src)
            src = buf
        x = src.repeat(world)                      # [world*npad]: chunk j goes to rank j
        y = a2a(x).view(world, npad)               # row j = rank j's bytes
        out[:, off:off + n].copy_(y[:, :n])
        off += n
    return out


def assemble(gathered_u8, shape, dtype, dim, world):
    """[world, nbytes] uint8 -> tensor equal to torch.cat([t_r for r in ranks], dim)."""
    g = gathered_u8.view(dtype).view(world, *shape)
    out_shape = list(shape)
    out_shape[dim] *= world
    return g.movedim(0, dim).reshape(out_shape)


def exact_all_gather(input_, dim, group, world, rank, slot_bytes, a2a):
    if dim < 0:
        dim += input_.dim()
    x = input_.contiguous()
    shape, dtype = tuple(x.shape), x.dtype
    if x.numel() == 0:
        out_shape = list(shape); out_shape[dim] *= world
        return x.new_empty(out_shape)
    flat = x.view(-1).view(torch.uint8)
    g = flat_gather_pieces(flat, world, slot_bytes, a2a)
    return assemble(g, shape, dtype, dim, world)


def _bytes(t):
    return t.detach().contiguous().cpu().view(-1).view(torch.uint8)


def _host_gather_check(input_, result, dim, cpu_group, world):
    import torch.distributed as dist
    local = input_.detach().contiguous().cpu()
    parts = [torch.empty_like(local) for _ in range(world)]
    dist.all_gather(parts, local, group=cpu_group)       # gloo: CPU, independent of RCCL
    ref = torch.cat(parts, dim=dim)
    ok = tuple(result.shape) == tuple(ref.shape) and torch.equal(_bytes(result), _bytes(ref))
    return ok, tuple(ref.shape)


def _capturing():
    try:
        return torch.cuda.is_current_stream_capturing()
    except Exception:
        return False


def install():
    if _STATE['installed'] or os.environ.get('DSV4_KP_AG', '') != 'a2a':
        return False
    from vllm.distributed import parallel_state as ps
    GC = ps.GroupCoordinator
    orig_ag = GC._all_gather_out_place
    orig_rs = getattr(GC, '_reduce_scatter_out_place', None)

    def _is_tp(self):
        try:
            return self is ps.get_tp_group() and self.world_size == 4
        except Exception:
            return False

    def _all_gather_out_place(self, input_, dim):
        if not _is_tp(self) or not input_.is_cuda:
            return orig_ag(self, input_, dim)
        if os.environ.get('DSV4_KP_AG_VIA_GRED') == '1' and True \
                and input_.dtype in (torch.bfloat16, torch.float32, torch.float16):
            # Exact all-gather through the (proven) kp_gred ordered all-reduce: each rank writes its slice into a zero
            # fp32 buffer; ((r0+r1)+r2)+r3 has exactly one nonzero term per element, so the sum is exact (only -0 -> +0).
            d = dim if dim >= 0 else dim + input_.dim()
            shp = list(input_.shape); full = shp.copy(); full[d] *= self.world_size
            slot = int(os.environ.get('DSV4_KP_V41_GRED_SLOT_MIB', '24')) << 20
            gather_lib = os.environ.get('DSV4_KP_DIRECT_GATHER_LIB')
            direct = (gather_lib and 0 < input_.numel()
                      and input_.dtype in (torch.bfloat16, torch.float32)
                      and (math.prod(shp[d:]) * input_.element_size()) % 16 == 0
                      and shp[0] <= int(os.environ.get('DSV4_KP_DIRECT_GATHER_MAX_ROWS', '16')))
            input_bytes = input_.numel() * input_.element_size()
            slice_rows = 0
            if os.environ.get('DSV4_KP_GATHER_SLICED') == '1' and d > 0:
                slice_rows = int(os.environ.get('DSV4_KP_SLICE_ROWS', '0'))
            if direct and d > 0 and input_bytes > slot:
                slot_rows = slot // (input_bytes // shp[0])
                if slot_rows:
                    slice_rows = min(slice_rows, slot_rows) if slice_rows > 0 else slot_rows
            if 0 < slice_rows < shp[0]:
                result = input_.new_empty(full)
                for start in range(0, shp[0], slice_rows):
                    end = start + slice_rows
                    result[start:end].copy_(_all_gather_out_place(self, input_[start:end], dim))
                return result
            direct = direct and input_bytes <= slot
            if direct:
                import kp_v41_commstream as CS
                from kp_v41_reduce import get_exchange
                if not _STATE.get('direct_loaded'):
                    torch.ops.load_library(gather_lib)
                    _STATE['direct_loaded'] = True
                    _log('direct gather active on rank%d' % self.rank_in_group)
                ex = get_exchange(self, slot)
                data = input_.contiguous()
                if data.data_ptr() % 16:
                    data = data.clone()
                res = CS.run(lambda: torch.ops.kp_gather.gather(
                    data, d, ex.seg, ex.slot_bytes, ex.rank, ex.seq, ex.err, ex.budget, ex.blocks))
                if (_STATE['calls'] + 1) % 2048 == 0 and not _capturing() and int(ex.err.item()):
                    raise RuntimeError('Direct gather timed out on a peer')
            else:
                buf = torch.zeros(full, dtype=torch.float32, device=input_.device)
                buf.narrow(d, self.rank_in_group * shp[d], shp[d]).copy_(input_)
                flat = buf.view(-1, full[-1])
                rows_per = max(1, slot // (full[-1] * 4))
                if flat.shape[0] <= rows_per:
                    red = self.all_reduce(flat)
                else:   # never fall back to RCCL: same fixed row chunking on every rank, each chunk within the gred slot
                    red = torch.cat([self.all_reduce(flat[i:i + rows_per].contiguous()) for i in range(0, flat.shape[0], rows_per)], 0)
                    _STATE['chunked'] = _STATE.get('chunked', 0) + 1
                    if _STATE['chunked'] in (1, 100):
                        _log('rank%d gred-gather chunked %s into %d-row pieces' % (self.rank_in_group, tuple(full), rows_per))
                res = red.view(full).to(input_.dtype)
            _STATE['calls'] += 1
            check_key = 'direct_left' if direct else 'selfcheck_left'
            count_key = 'direct_checked' if direct else 'checked'
            if _STATE[check_key] > 0 and not _capturing():
                _STATE[check_key] -= 1
                import torch.distributed as dist
                loc = input_.detach().contiguous().cpu()
                parts = [torch.empty_like(loc) for _ in range(self.world_size)]
                dist.all_gather(parts, loc, group=self.cpu_group)
                ref = torch.cat(parts, dim=d)
                got = res.detach().cpu()
                if direct:
                    ref = ref.float().add_(0.0).to(ref.dtype)
                    bits = torch.int16 if ref.dtype == torch.bfloat16 else torch.int32
                    ok = torch.equal(got.view(bits), ref.view(bits))
                else:
                    ok = torch.equal(got.float(), ref.float())   # numeric equality (-0 == +0)
                _STATE[count_key] += 1
                label = 'direct' if direct else 'gred'
                _log('rank%d %s-gather selfcheck #%d shape=%s dim=%d -> %s' % (self.rank_in_group, label, _STATE[count_key], tuple(ref.shape), dim, 'EXACT' if ok else 'MISMATCH'))
                if not ok:
                    raise RuntimeError('gred-gather mismatch')
            return res
        comm = _comm_for(self.device_group)
        a2a = comm.all_to_all
        import kp_v41_commstream as CS
        if os.environ.get('DSV4_KP_AG_SYNC', '1') == '1' and not _capturing():
            torch.cuda.synchronize()   # device-wide: no producer on ANY stream may still be writing input_
        res = CS.run(lambda: exact_all_gather(input_, dim, self.device_group, self.world_size, self.rank_in_group, comm.slot, a2a))
        _STATE['calls'] += 1
        if _STATE['calls'] % _ERR_EVERY == 0 and not _capturing() and int(comm.err.item()) != 0:
            raise RuntimeError('kp_a2a reported err=%d (spin timeout) in all_gather' % int(comm.err.item()))
        key = (tuple(input_.shape), str(input_.dtype), dim)
        if os.environ.get('DSV4_KP_AG_LOG') == '1' and key not in _STATE['seen']:
            _STATE['seen'].add(key)
            _log('rank%d all_gather shape=%s dtype=%s dim=%d capturing=%s' % (self.rank_in_group, key[0], key[1], dim, _capturing()))
        if _STATE['selfcheck_left'] > 0 and not _capturing():
            _STATE['selfcheck_left'] -= 1
            ok, rshape = _host_gather_check(input_, res, dim if dim >= 0 else dim + input_.dim(), self.cpu_group, self.world_size)
            _STATE['checked'] += 1
            _log('rank%d selfcheck #%d shape=%s dim=%d -> %s' % (self.rank_in_group, _STATE['checked'], rshape, dim, 'EXACT' if ok else 'MISMATCH'))
            if not ok:
                raise RuntimeError('kp_v41_gather self-check MISMATCH vs host gather (shape %s dim %d)' % (rshape, dim))
        return res

    GC._all_gather_out_place = _all_gather_out_place
    _GCREF['GC'] = GC

    if orig_rs is not None and _STATE['rs_left'] > 0:
        def _reduce_scatter_out_place(self, input_, dim):
            out = orig_rs(self, input_, dim)
            if _is_tp(self) and _STATE['rs_left'] > 0 and not _capturing():
                _STATE['rs_left'] -= 1
                import torch.distributed as dist
                local = input_.detach().double().cpu().contiguous()
                dist.all_reduce(local, group=self.cpu_group)
                d = dim if dim >= 0 else dim + input_.dim()
                ref = local.chunk(self.world_size, dim=d)[self.rank_in_group]
                diff = (out.detach().double().cpu() - ref).abs().max().item()
                _log('rank%d reduce_scatter detect shape=%s dim=%d max|diff| vs fp64 host=%.3e' % (self.rank_in_group, tuple(input_.shape), dim, diff))
            return out
        GC._reduce_scatter_out_place = _reduce_scatter_out_place

    _STATE['installed'] = True
    _log('installed: TP all_gather -> kp_a2a (selfcheck %d, rs_detect %d)' % (_STATE['selfcheck_left'], _STATE['rs_left']))
    return True
