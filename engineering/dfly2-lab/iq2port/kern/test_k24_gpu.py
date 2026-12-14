"""[k24 variant: manifest from DSV4_KP_TEST_MANIFEST (default UD-IQ3_XXS), lib default k24, + h5 vs h bitwise] GPU test of kp_iq on real V4.1 GSQ-RCO expert tensors (one GPU). Run only inside a guarded window (GPU lock held, prod stopped).
1) dequant exactness vs gguf-py (numpy) for each IQ type present  2) moe_gemv vs fp64 reference + bitwise determinism
3) decode microbench (bandwidth). Writes JSON to argv[1]."""
import sys, json, time, glob, os
sys.path.append('/opt/deepseek-v41/kernels/kp_v41/iq2port/venv/lib/python3.12/site-packages')
import numpy as np, torch
from gguf import GGUFReader, dequantize
LIB = sys.argv[2] if len(sys.argv) > 2 and sys.argv[2] else '/opt/deepseek-v41/kernels/kp_v41/iq2port/kern/build/k24/kp_iq_k24.so'
torch.ops.load_library(LIB)
man = json.load(open(os.environ.get('DSV4_KP_TEST_MANIFEST', '/opt/deepseek-v41/model-storage/models/V41-UDIQ3XXS-hybrid-local/kp_iq_manifest.json')))
picked = {}
for k, v in sorted(man.items(), key=lambda kv: (int(kv[0].split('.')[0]), kv[0])):
    picked.setdefault(v['ggml_type'], (k, v))
readers = {}
res = dict(lib=LIB, device=torch.cuda.get_device_name(0), cases=[])
torch.manual_seed(0)
for tname, (key, v) in picked.items():
    r = readers.setdefault(v['file'], GGUFReader(v['file'], 'r'))
    t = [t for t in r.tensors if t.data_offset == v['data_offset']][0]
    E, N, RB = t.data.shape; K = v['in_features']; tid = v['ggml_type_id']
    ex = [0, 1, 7, E - 1]
    raw = np.ascontiguousarray(t.data[ex])                                 # [4, N, RB]
    ref = np.stack([dequantize(raw[i], t.tensor_type).astype(np.float32).reshape(N, K) for i in range(len(ex))])
    w = torch.from_numpy(raw).cuda()
    got = torch.ops.kp_iq.dequant(w.view(-1, RB), tid, K, 1).view(len(ex), N, K).cpu().numpy()
    diff = np.abs(got - ref); ulp_bad = int((got.view(np.int32) != ref.view(np.int32)).sum())
    case = dict(key=key, type=tname, shape=[int(E), int(N), int(K)], dequant_max_abs=float(diff.max()), dequant_bitwise_mismatch=ulp_bad)
    # moe_gemv: 4 tokens, routes over the 4 sampled experts (local expert index 0..3 in w)
    T = 4
    x = torch.randn(T, K, device='cuda', dtype=torch.bfloat16)
    routes = [(0, 0), (0, 1), (1, 2), (2, 2), (3, 0), (3, 3), (1, 3)]        # (local expert, token)
    routes.sort(key=lambda p: p[0])
    grp_e, grp_off, tok = [], [0], []
    for e in sorted(set(p[0] for p in routes)):
        ts = [p[1] for p in routes if p[0] == e]; grp_e.append(e); tok += ts; grp_off.append(len(tok))
    ge = torch.tensor(grp_e, dtype=torch.int32, device='cuda'); go = torch.tensor(grp_off, dtype=torch.int32, device='cuda')
    rt = torch.tensor(tok, dtype=torch.int32, device='cuda')
    outs = [torch.ops.kp_iq.moe_gemv(x, w, tid, K, ge, go, rt, len(tok)) for _ in range(5)]
    det = all(torch.equal(outs[0], o) for o in outs[1:])
    xd = x.double().cpu().numpy(); refy = np.stack([ref[e].astype(np.float64) @ xd[tk] for e, tk in [(grp_e[i], tok[j]) for i in range(len(grp_e)) for j in range(grp_off[i], grp_off[i + 1])]])
    y = outs[0].double().cpu().numpy()
    # expert-major graph-safe variant over the same routes: sorted_off per local expert (4 experts), must equal moe_gemv bitwise
    cnt = [grp_off[grp_e.index(e) + 1] - grp_off[grp_e.index(e)] if e in grp_e else 0 for e in range(len(ex))]
    soff = torch.tensor([0] + list(np.cumsum(cnt)), dtype=torch.int32, device='cuda')
    ye = torch.zeros(len(tok), N, device='cuda', dtype=torch.float32)
    torch.ops.kp_iq.moe_gemv_e(x, w, tid, K, soff, rt, ye)
    case['gemv_e_bitwise_equal'] = bool(torch.equal(ye, outs[0]))
    # h5 (LDS tables, decode path) must equal moe_gemv_h bitwise (all 4 sampled experts VRAM-resident: emap = identity)
    emap = torch.arange(len(ex), dtype=torch.int32, device='cuda'); wc = w[:1]
    geh = ge.clone(); gb = go[:-1].contiguous(); gn = go[1:].contiguous()
    yh = torch.zeros(len(tok), N, device='cuda'); y5 = torch.zeros_like(yh)
    torch.ops.kp_iq.moe_gemv_h(x, w, wc, emap, tid, K, geh, gb, gn, rt, yh, 16)
    torch.ops.kp_iq.moe_gemv_h5(x, w, wc, emap, tid, K, geh, gb, gn, rt, y5, 2, 8)
    case['h5_bitwise_equal_h'] = bool(torch.equal(yh, y5)); case['h_bitwise_equal_gemv'] = bool(torch.equal(yh, outs[0]))
    case.update(gemv_rel_err=float(np.linalg.norm(y - refy) / np.linalg.norm(refy)), gemv_deterministic=bool(det))
    # microbench: decode-like, 1 token x 6 experts and 4 tokens x 24 routes over all E experts (full tensor on GPU)
    wall = torch.from_numpy(np.ascontiguousarray(t.data)).cuda()
    for nt, nroute in ((1, 6), (4, 24)):
        xs = torch.randn(nt, K, device='cuda', dtype=torch.bfloat16)
        ids = torch.randperm(E)[:nroute].sort().values
        ge = ids.int().cuda(); go = torch.arange(0, nroute + 1, dtype=torch.int32, device='cuda'); rt = (torch.arange(nroute) % nt).int().cuda()
        for _ in range(3): torch.ops.kp_iq.moe_gemv(xs, wall, tid, K, ge, go, rt, nroute)
        torch.cuda.synchronize(); t0 = time.perf_counter(); it = 50
        for _ in range(it): torch.ops.kp_iq.moe_gemv(xs, wall, tid, K, ge, go, rt, nroute)
        torch.cuda.synchronize(); dt = (time.perf_counter() - t0) / it
        case[f'bench_t{nt}_r{nroute}_ms'] = round(dt * 1e3, 4); case[f'bench_t{nt}_r{nroute}_GBps'] = round(nroute * N * RB / dt / 1e9, 1)
        cnt = torch.zeros(E, dtype=torch.int64); cnt[ids] = 1
        soff = torch.cat([torch.zeros(1, dtype=torch.int64), cnt.cumsum(0)]).int().cuda(); ye = torch.zeros(nroute, N, device='cuda')
        for _ in range(3): torch.ops.kp_iq.moe_gemv_e(xs, wall, tid, K, soff, rt, ye)
        torch.cuda.synchronize(); t0 = time.perf_counter()
        for _ in range(it): torch.ops.kp_iq.moe_gemv_e(xs, wall, tid, K, soff, rt, ye)
        torch.cuda.synchronize(); dt = (time.perf_counter() - t0) / it
        case[f'bench_e_t{nt}_r{nroute}_ms'] = round(dt * 1e3, 4)
    del wall; torch.cuda.empty_cache()
    res['cases'].append(case); print(json.dumps(case), flush=True)
res['pass'] = all(c['dequant_bitwise_mismatch'] == 0 and c['gemv_deterministic'] and c['gemv_rel_err'] < 1e-5 and c['gemv_e_bitwise_equal'] and c['h5_bitwise_equal_h'] for c in res['cases'])
json.dump(res, open(sys.argv[1], 'w'), indent=1); print('PASS' if res['pass'] else 'FAIL'); sys.exit(0 if res['pass'] else 1)
