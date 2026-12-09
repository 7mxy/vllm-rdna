"""Persistent-segment wrapper for kp_a2a, for the ShardQ wiring. Lazily registers one shared /dev/shm host
segment per worker group (rank 0 creates, peers open, coordinated by the TP group), then exposes
all_to_all(x) that chunks x into `world` equal token-chunks and runs the exact host-shm all-to-all.

Usage (in the attention forward, under DSV4_KP_SHARDQ):
    comm = KpA2A.get(tp_group)        # once; cached
    y = comm.all_to_all(x)            # x: [world*chunk_rows, width] contiguous; y same shape, chunks gathered
The op moves bits only (dtype-agnostic, bitwise-exact). x's leading dim must be divisible by world and the
per-chunk byte size a multiple of 16 and <= slot_bytes."""
import ctypes, mmap, os
import torch

_LIB = os.environ.get('KP_A2A_LIB', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'build', 'a1', 'kp_a2a_a1.so'))
_SLOT = int(os.environ.get('KP_A2A_SLOT_BYTES', str(48 << 20)))  # per rank per slot-set
_loaded = False
_cache = {}


def _load():
    global _loaded
    if not _loaded:
        torch.ops.load_library(_LIB); _loaded = True


class KpA2A:
    def __init__(self, group):
        import torch.distributed as dist
        _load()
        self.group = group
        self.rank = dist.get_rank(group)
        self.world = dist.get_world_size(group)
        dev = torch.cuda.current_device()
        self.dev = torch.device('cuda', dev)
        # one shared segment for the group: a stable path keyed on the group's ranks + a run id
        key = os.environ.get('KP_A2A_KEY', 'dsv4shardq-%d' % os.getppid())
        path = '/dev/shm/kp-a2a-%s' % key
        size = 4096 + 2 * self.world * _SLOT
        if self.rank == 0:
            fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_TRUNC, 0o600); os.ftruncate(fd, size)
        dist.barrier(group)
        if self.rank != 0:
            fd = os.open(path, os.O_RDWR)
        self._mm = mmap.mmap(fd, size); os.close(fd)
        addr = ctypes.addressof(ctypes.c_char.from_buffer(self._mm))
        self.seg = torch.ops.kp_a2a.register_host(addr, size)
        self.seq = torch.zeros(1, dtype=torch.int64, device=self.dev)
        self.err = torch.zeros(1, dtype=torch.int32, device=self.dev)
        self.slot = _SLOT
        self.budget = int(os.environ.get('KP_A2A_BUDGET_TICKS', str(20 * 100_000_000)))
        dist.barrier(group)
        self._path = path if self.rank == 0 else None

    @classmethod
    def get(cls, group):
        import torch.distributed as dist
        gid = id(group)
        if gid not in _cache:
            _cache[gid] = cls(group)
        return _cache[gid]

    def all_to_all(self, x: torch.Tensor) -> torch.Tensor:
        """x contiguous, x.shape[0] % world == 0, per-chunk bytes multiple of 16 and <= slot. Returns the
        all-to-all'd tensor (same shape; out-chunk j = peer j's chunk `rank`)."""
        assert x.is_cuda and x.is_contiguous()
        assert x.shape[0] % self.world == 0, 'leading dim must be divisible by world'
        return torch.ops.kp_a2a.all_to_all(x, self.seg, self.slot, self.rank, self.seq, self.err, self.budget, 72)
