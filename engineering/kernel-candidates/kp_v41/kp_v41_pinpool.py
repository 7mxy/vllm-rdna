"""Fast pinned host pool for UVA weight offload (arm-only, DSV4_KP_PINPOOL=1).

Stock UVAOffloader does p.data.to('cpu').pin_memory() per parameter (hipHostMalloc, portable = mapped into all 4
visible GPUs) -> ~130 GB pinned 4 KB page at a time across 4 ranks took ~25 min of every boot. Here each rank
mmaps ONE anonymous region (THP-advised), registers it once with hipHostRegister(Mapped, NOT Portable -> only this
rank's GPU maps it), and hands out 4 KiB-aligned slices; params become UVA views of those slices. Bytes identical.
Env: DSV4_KP_PINPOOL_GB (default 40 per rank)."""
import ctypes, mmap, os, sys
import torch

_P = {}


def _log(m):
    sys.stderr.write('[kp-v41-pinpool] %s\n' % m); sys.stderr.flush()


def _hip():
    for n in ('libamdhip64.so', 'libamdhip64.so.6', 'libamdhip64.so.7'):
        try:
            return ctypes.CDLL(n)
        except OSError:
            pass
    import glob
    for f in glob.glob(os.path.join(os.path.dirname(torch.__file__), 'lib', 'libamdhip64*')) + \
             glob.glob('/opt/deepseek-v41/venv/lib/python3.12/site-packages/_rocm_sdk_core/lib/libamdhip64*'):
        try:
            return ctypes.CDLL(f)
        except OSError:
            pass
    raise OSError('libamdhip64 not found')


def _pool():
    if 'buf' in _P:
        return _P
    size = int(float(os.environ.get('DSV4_KP_PINPOOL_GB', '40')) * (1 << 30))
    size = (size + (2 << 20) - 1) // (2 << 20) * (2 << 20)
    mm = mmap.mmap(-1, size, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
    addr = ctypes.addressof(ctypes.c_char.from_buffer(mm))
    libc = ctypes.CDLL(None)
    libc.madvise(ctypes.c_void_p(addr), ctypes.c_size_t(size), 14)   # MADV_HUGEPAGE
    hip = _hip()
    hip.hipHostRegister.argtypes = (ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint)
    flags = int(os.environ.get('DSV4_KP_PINPOOL_FLAGS', '3'))   # 1 Portable | 2 Mapped
    rc = hip.hipHostRegister(ctypes.c_void_p(addr), ctypes.c_size_t(size), flags)
    if rc != 0:
        raise RuntimeError('hipHostRegister failed rc=%d' % rc)
    _P.update(mm=mm, addr=addr, size=size, off=0, buf=torch.frombuffer(mm, dtype=torch.uint8))
    _log('pool %.1f GiB registered (flags %d)' % (size / 2**30, flags))
    return _P


def host_like(t):
    P = _pool()
    nb = t.numel() * t.element_size()
    off = (P['off'] + 4095) // 4096 * 4096
    if off + nb > P['size']:
        raise RuntimeError('pinpool exhausted: need %d more bytes; raise DSV4_KP_PINPOOL_GB' % (off + nb - P['size']))
    P['off'] = off + nb
    return P['buf'][off:off + nb].view(t.dtype).view(t.shape)


def install():
    from vllm.model_executor.offloader import uva as U
    from vllm.utils.torch_utils import get_accelerator_view_from_cpu_tensor
    cls = U.UVAOffloader

    def _maybe_offload_to_cpu(self, module, prefix=''):
        if (params := next(module.parameters(), None)) is None:
            return module
        if params.device == torch.device('cpu') or self.cpu_offload_bytes >= self.cpu_offload_max_bytes:
            return module
        if not self.uva_offloading:
            raise RuntimeError('kp_v41_pinpool requires UVA offloading')
        for name, p in module.named_parameters():
            if self.cpu_offload_bytes >= self.cpu_offload_max_bytes:
                break
            if p.device.type == 'cpu' or getattr(p, '_vllm_is_uva_offloaded', False):
                continue
            if self.cpu_offload_params and not any(f'.{x}.' in f'.{prefix}{name}.' for x in self.cpu_offload_params):
                continue
            host = host_like(p.data)
            host.copy_(p.data)
            p.data = get_accelerator_view_from_cpu_tensor(host)
            p._vllm_is_uva_offloaded = True
            p._kp_host = host
            self.cpu_offload_bytes += p.data.numel() * p.data.element_size()
        return module
    cls._maybe_offload_to_cpu = _maybe_offload_to_cpu
    _log('installed')
