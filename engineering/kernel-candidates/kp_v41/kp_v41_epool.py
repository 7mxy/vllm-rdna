"""Shared expert host pools for dynamic expert balancing (DSV4_KP_IQ_BAL=1).

Each rank allocates its host-resident expert stacks (LRU-initial + cold experts, ~24 GiB) from ONE /dev/shm file
(MAP_SHARED, hipHostRegister Mapped) instead of the private THP pinpool, and publishes a manifest (per layer and weight:
offset, shape, the global expert ids in stack order, the static-hot set). Peers map and register the other ranks' files on
first use, so any GPU can read any movable expert zero-copy (measured 2026-11-25: 4 KiB-page shm reads at the same 24 GB/s as
the THP pool). No extra RAM: the same pages, mapped four times.
Env: DSV4_KP_EPOOL_GB (default 24.5 per rank)."""
import ctypes, json, mmap, os, sys, time
import torch

WORLD = 4
_P = {'peers': {}, 'man': {'layers': {}}, 'views': {}}


def _log(m):
    sys.stderr.write('[kp-v41-epool] %s\n' % m); sys.stderr.flush()


def _key():
    return os.environ.get('KP_A2A_KEY') or str(os.getppid())


def _path(r):
    return '/dev/shm/kp-v41-epool-%s-r%d' % (_key(), r)


def _register(mm, size):
    from kp_v41_pinpool import _hip
    hip = _hip()
    hip.hipHostRegister.argtypes = (ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint)
    addr = ctypes.addressof(ctypes.c_char.from_buffer(mm))
    t0 = time.time()
    rc = hip.hipHostRegister(ctypes.c_void_p(addr), ctypes.c_size_t(size), int(os.environ.get('DSV4_KP_EPOOL_FLAGS', '3')))
    if rc != 0:
        raise RuntimeError('epool: hipHostRegister failed rc=%d' % rc)
    return time.time() - t0


def _own():
    if 'mm' in _P:
        return _P
    from kp_v41_iq import _rank
    r = _rank()
    size = int(float(os.environ.get('DSV4_KP_EPOOL_GB', '24.5')) * (1 << 30))
    size = (size + (2 << 20) - 1) // (2 << 20) * (2 << 20)
    p = _path(r)
    fd = os.open(p, os.O_RDWR | os.O_CREAT | os.O_TRUNC, 0o600)
    os.ftruncate(fd, size)
    mm = mmap.mmap(fd, size); os.close(fd)
    import atexit
    atexit.register(lambda q=p: [os.path.exists(x) and os.unlink(x) for x in (q, q + '.json')])
    dt = _register(mm, size)
    _P.update(mm=mm, size=size, off=0, rank=r, buf=torch.frombuffer(mm, dtype=torch.uint8))
    _log('rank%d own pool %s %.1f GiB registered in %.1f s' % (r, p, size / 2**30, dt))
    return _P


def host_like_shared(template, L, w):
    P = _own()
    nb = template.numel() * template.element_size()
    off = (P['off'] + 4095) // 4096 * 4096
    if off + nb > P['size']:
        raise RuntimeError('epool exhausted: need %d more bytes; raise DSV4_KP_EPOOL_GB' % (off + nb - P['size']))
    P['off'] = off + nb
    P['man']['layers'].setdefault(str(L), {})[w] = {'off': off, 'shape': list(template.shape)}
    return P['buf'][off:off + nb].view(template.dtype).view(template.shape)


def record_layer(L, glob_ids, cold_idx, static_idx, n_layers_expected=40):
    """cold_idx / static_idx are local indices; stored as global ids in host-stack order / static-hot set."""
    P = _own()
    ent = P['man']['layers'].setdefault(str(L), {})
    ent['cold_glob'] = [int(glob_ids[e]) for e in cold_idx]
    ent['static_glob'] = sorted(int(glob_ids[e]) for e in static_idx)
    ent['all_glob'] = [int(g) for g in glob_ids]
    P['man']['n_layers'] = len(P['man']['layers'])
    P['man']['complete'] = P['man']['n_layers'] >= n_layers_expected
    tmp = _path(P['rank']) + '.json.tmp'
    with open(tmp, 'w') as f:
        json.dump(P['man'], f)
    os.replace(tmp, _path(P['rank']) + '.json')


def manifest(r, timeout=600):
    if r == _own()['rank']:
        return _P['man']
    pr = _P['peers'].get(r)
    if pr is None:
        t0 = time.time()
        while True:
            try:
                m = json.load(open(_path(r) + '.json'))
                if m.get('complete'):
                    break
            except (FileNotFoundError, json.JSONDecodeError):
                pass
            if time.time() - t0 > timeout:
                raise RuntimeError('epool: rank %d manifest not complete' % r)
            time.sleep(0.2)
        fd = os.open(_path(r), os.O_RDWR)
        size = os.fstat(fd).st_size
        mm = mmap.mmap(fd, size); os.close(fd)
        dt = _register(mm, size)
        pr = _P['peers'][r] = {'man': m, 'mm': mm, 'buf': torch.frombuffer(mm, dtype=torch.uint8)}
        _log('rank%d mapped peer %d pool %.1f GiB in %.1f s' % (_own()['rank'], r, size / 2**30, dt))
    return pr['man']


def peer_cold(r, L, w):
    """UVA device view of rank r's host stack for (layer, weight)."""
    k = (r, L, w)
    v = _P['views'].get(k)
    if v is None:
        manifest(r)
        pr = _P['peers'][r]
        e = pr['man']['layers'][str(L)][w]
        nb = 1
        for s in e['shape']:
            nb *= s
        host = pr['buf'][e['off']:e['off'] + nb].view(torch.uint8).view(e['shape'])
        from vllm.utils.torch_utils import get_accelerator_view_from_cpu_tensor
        v = get_accelerator_view_from_cpu_tensor(host); v._kp_host = host
        _P['views'][k] = v
    return v
