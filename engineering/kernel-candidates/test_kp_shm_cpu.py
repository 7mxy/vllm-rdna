"""CPU test of kp_shm_reduce.Exchange: 4 processes, ordered sum equals the direct ordered sum bit for bit."""
import os, subprocess, sys, json, tempfile
if len(sys.argv) > 1:
    rank, path, out = int(sys.argv[1]), sys.argv[2], sys.argv[3]
    os.environ['DSV4_KP_SHM_REGISTER'] = '0'
    import torch, kp_shm_reduce as shm
    ex = shm.Exchange(path, rank, 1 << 20, create=(rank == 0))
    ok = True
    for i in range(50):
        parts = [(torch.randn((70, 96), generator=torch.Generator().manual_seed(1000 * r + i)) * 3).to(torch.bfloat16 if i % 2 else torch.float32) for r in range(4)]
        want = parts[0].clone()
        for r in range(1, 4):
            want.add_(parts[r])
        got = ex.reduce(parts[rank])
        view = torch.int16 if got.dtype == torch.bfloat16 else torch.int32
        ok = ok and bool(torch.equal(got.view(view), want.view(view)))
    json.dump(dict(rank=rank, ok=ok, n=ex.n), open(out, 'w'))
    sys.exit(0)
d = tempfile.mkdtemp(); path = '/dev/shm/dsv4-kp-shm-cputest-%d' % os.getpid()
procs = [subprocess.Popen([sys.executable, '-B', __file__, str(r), path, os.path.join(d, 'r%d.json' % r)]) for r in range(4)]
codes = [p.wait(timeout=120) for p in procs]
rows = [json.load(open(os.path.join(d, 'r%d.json' % r))) for r in range(4)]
assert codes == [0, 0, 0, 0] and all(r['ok'] and r['n'] == 50 for r in rows), (codes, rows)
assert not os.path.exists(path), 'segment not cleaned up'
print('kp_shm_reduce cpu ok', rows)
