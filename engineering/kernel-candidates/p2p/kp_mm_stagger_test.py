"""One-GPU exactness and replay timing of the isolated stagger-order GEMM.

Only run through the bounded exclusive window. Never patches torch or production.
"""
import hashlib
import json
import os
from pathlib import Path
import statistics
import sys
import time

import numpy as np

KP = Path('/opt/deepseek-v41/kernels')
LIB = KP / 'kp_mm/build/as1/kp_mm_as1.so'
LIB_SHA = 'b49e37fadddd49e21f1cdd9f4162119aa36d373c0ff5ff8519f386260d0ab8c3'
FIXTURE = Path('/opt/deepseek-v41/archive/codex-bench/artifacts/dsv4-recovery-20261027/fast-correct-dspark-20261104/retrieval-j16kv2/kp-mm-probe3.npz')


def main():
    runtime = '/opt/deepseek-v41/splitk/runtime'
    sys.path.insert(0, runtime)
    os.chdir(runtime)
    import torch
    torch.cuda.set_device(0)
    assert hashlib.sha256(LIB.read_bytes()).hexdigest() == LIB_SHA
    torch.ops.load_library(str(LIB))
    arm = Path(os.environ['ARM_OUT'])
    result = dict(library=str(LIB), library_sha256=LIB_SHA, cases=0, failures=[], timing=[])
    checks = [0, 0, 0, 0]
    failed = [0, 0, 0, 0]

    def check(x, w, ref, label):
        result['cases'] += 1
        assert x.dtype == w.dtype == torch.bfloat16 and ref.dtype == torch.float32
        for variant in range(4):
            got = torch.ops.kp_mm_stagger.mm(x, w, variant)
            different = int(torch.count_nonzero(got.view(torch.int32) != ref.view(torch.int32)))
            checks[variant] += 1
            if different:
                failed[variant] += 1
                if len(result['failures']) < 16:
                    result['failures'].append(dict(label=label, m=x.shape[0], n=w.shape[0], variant=variant, differing_elements=different))

    with np.load(FIXTURE, allow_pickle=False) as data:
        for n in (64, 160, 512, 1024, 2048):
            w = torch.from_numpy(data[f'w_n{n}'].copy()).to(device='cuda', dtype=torch.bfloat16)
            for m in (1, 4, 8, 12, 16):
                x = torch.from_numpy(data[f'x_m{m}_n{n}'].copy()).to(device='cuda', dtype=torch.bfloat16)
                ref = torch.from_numpy(data[f'ref_m{m}_n{n}'].copy()).to('cuda')
                # First assert the retained reference is still the live BLAS result.
                live = torch.mm(x, w.T, out_dtype=torch.float32)
                if not torch.equal(live.view(torch.int32), ref.view(torch.int32)):
                    raise RuntimeError(f'Retained BLAS fixture differs on this runtime: M={m} N={n}')
                check(x, w, ref, 'captured')

    generator = torch.Generator().manual_seed(20261111)
    for n in (64, 160, 512, 1024, 2048):
        for m in range(1, 17):
            for sx, sw in ((1.0, 0.02), (30.0, 0.5), (0.01, 0.001)):
                x = (torch.randn((m, 4096), generator=generator) * sx).to(device='cuda', dtype=torch.bfloat16)
                w = (torch.randn((n, 4096), generator=generator) * sw).to(device='cuda', dtype=torch.bfloat16)
                check(x, w, torch.mm(x, w.T, out_dtype=torch.float32), f'random-{sx}-{sw}')
        for m in (4, 12):
            for position in (0, 15, 16, 47, 48, 4080, 4095):
                x = torch.ones((m, 4096), dtype=torch.bfloat16, device='cuda')
                w = torch.ones((n, 4096), dtype=torch.bfloat16, device='cuda')
                x[:, position] = 2 ** 27
                x[:, (position + 1) % 4096] = -(2 ** 27)
                check(x, w, torch.mm(x, w.T, out_dtype=torch.float32), f'cancellation-{position}')
            x = torch.full((m, 4096), -0.0, dtype=torch.bfloat16, device='cuda')
            check(x, w, torch.mm(x, w.T, out_dtype=torch.float32), 'negative-zero')
    result['checks_per_variant'] = checks
    result['failed_cases_per_variant'] = failed
    print('EXACTNESS', json.dumps(dict(cases=result['cases'], checks=checks, failed=failed, failures=result['failures'])), flush=True)

    def bench(fn):
        for _ in range(3):
            fn()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            outputs = [fn() for _ in range(20)]
        graph.replay()
        torch.cuda.synchronize()
        samples = []
        for _ in range(4):
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            graph.replay()
            end.record()
            end.synchronize()
            samples.append(start.elapsed_time(end) * 1000 / 20)
            time.sleep(0.05)
        del graph, outputs
        return dict(median_us=statistics.median(samples), min_us=min(samples), samples_us=samples)

    for m in (4, 12):
        for n in (64, 160, 512, 1024, 2048):
            x = torch.randn((m, 4096), generator=generator).to(device='cuda', dtype=torch.bfloat16)
            w = torch.randn((n, 4096), generator=generator).to(device='cuda', dtype=torch.bfloat16)
            row = dict(m=m, n=n, blas=bench(lambda: torch.mm(x, w.T, out_dtype=torch.float32)), candidates=[])
            for variant in range(4):
                row['candidates'].append(dict(variant=variant, **bench(lambda v=variant: torch.ops.kp_mm_stagger.mm(x, w, v))))
            result['timing'].append(row)
            print('TIMING', json.dumps(row), flush=True)
    result['all_bitwise_equal'] = not any(failed)
    with (arm / 'kp-mm-stagger-test.json').open('x') as stream:
        json.dump(result, stream, indent=2)
    (arm / 'verdict.json').write_text(json.dumps(dict(p2p_gather=result['all_bitwise_equal'],
        _run_id=os.environ.get('DSV4_RUN_ID'), _revision=os.environ.get('DSV4_EXPERIMENT_REVISION'))))
    return 0 if result['all_bitwise_equal'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
