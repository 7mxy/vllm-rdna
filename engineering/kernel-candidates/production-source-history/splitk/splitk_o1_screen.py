"""Fail-fast GPU screen: qualified split-K (S) versus O1 pooled workspace (O).

S = `dsv4_splitk_loader.ordered` (fresh FP32 workspace per call, frozen kernel).
O = `dsv4_splitk_o1.ModelAdapter.ordered` (fixed-size pooled workspace, same
    frozen kernel and identical operator arguments).

This arm ONLY establishes (a) bitwise equality of the O1 pooled path against the
qualified split-K path on the existing Stage B decode/prefill shapes and devices,
(b) stale-buffer safety across interleaved changed-route/size reuse, (c) nonzero
pooled reuse on each device, and (d) a paired whole-helper latency observation.
It is NOT a model-level speedup and does NOT modify any numerical source.
"""
import hashlib
import json
import os
from pathlib import Path
import statistics
import sys
import time

HERE = Path(__file__).resolve().parent
ORIGINAL = Path('/opt/deepseek-v41/host/projects/dsv4-fast-correct-dspark-20261104/runtime')
RELATIVE = Path('vllm/model_executor/layers/fused_moe/experts/rdna2_mxfp4_moe.py')

# Decode-focused Stage B shapes plus one prefill shape. Same palette/routing
# generators as the sealed `splitk_kernel_matrix.py` so inputs are reproducible.
CASES = [
    dict(name='gate-up-c1', m=1, k=4096, n=4096, e=8, topk=6, block=1, route='random'),
    dict(name='gate-up-c4', m=4, k=4096, n=4096, e=8, topk=6, block=1, route='alternating'),
    dict(name='down-c1', m=6, k=2048, n=4096, e=8, topk=1, block=1, route='random'),
    dict(name='down-c4', m=24, k=2048, n=4096, e=8, topk=1, block=1, route='alternating'),
    dict(name='repro-E40', m=6, k=2048, n=4096, e=40, topk=1, block=1, route='random'),
    dict(name='prefill512', m=512, k=4096, n=4096, e=4, topk=6, block=8, route='random'),
]
TIMING_DEVICE = 0
WARMUP = 5
REPEATS = 30


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def summary(values):
    ordered = sorted(values)
    return dict(n=len(values), median=statistics.median(values),
                p10=ordered[int((len(values) - 1) * .1)],
                p90=ordered[int((len(values) - 1) * .9)],
                mean=statistics.mean(values), stdev=statistics.stdev(values))


def first_difference(left, right):
    mismatch = left.contiguous().view(torch_view_dtype()) != right.contiguous().view(torch_view_dtype())
    locations = mismatch.nonzero()
    if not locations.numel():
        return None
    index = tuple(int(i) for i in locations[0].tolist())
    return dict(index=list(index),
                s_bits=int(left.contiguous().view(torch_view_dtype())[index].item()) & 0xffffffff,
                o_bits=int(right.contiguous().view(torch_view_dtype())[index].item()) & 0xffffffff,
                s_value=repr(float(left[index].item())), o_value=repr(float(right[index].item())))


def torch_view_dtype():
    import torch
    return torch.int32


def build_case(torch, np, ops_align, device, case, index):
    rng = np.random.default_rng(400 + index)
    m, k, n, e, topk, block = [case[key] for key in ('m', 'k', 'n', 'e', 'topk', 'block')]
    palette = np.array([0, 128, 1, 129, 16, 144, 32, 160, 48, 176, 56, 184, 64, 192,
                        80, 208, 96, 224, 112, 240, 126, 254], dtype=np.uint8)
    a = torch.from_numpy(rng.choice(palette, size=(m, k))).to(device)
    a_scales = torch.from_numpy(rng.integers(124, 131, size=(m, k // 128), dtype=np.uint8)).to(device)
    w = torch.from_numpy(rng.integers(0, 2 ** 32, size=(e, k // 8, n), dtype=np.uint32)).to(device)
    scales = torch.from_numpy(rng.integers(113, 126, size=(e, k // 32, n), dtype=np.uint8)).to(device)
    global_e = e + (2 if case['route'].startswith('remote') else 0)
    if case['route'] == 'alternating':
        routes = (np.arange(m * topk) % e).astype(np.int32).reshape(m, topk)
    else:
        routes = rng.integers(0, global_e, size=(m, topk), dtype=np.int32)
    expert_map = torch.tensor(list(range(e)) + [-1] * (global_e - e), dtype=torch.int32, device=device)
    ids, experts, count = ops_align(torch.from_numpy(routes).to(device), block, global_e,
                                    expert_map, ignore_invalid_experts=True)
    return dict(a=a, a_scales=a_scales, w=w, scales=scales, ids=ids, experts=experts,
                count=count, topk=topk, block=block, m=m, k=k, n=n, e=e, device=device,
                sorted_capacity=int(ids.numel()), padded=int(count.item()))


def run_s(loader, args, torch):
    output = torch.zeros((args['m'] * args['topk'], args['n']), dtype=torch.float32, device=args['device'])
    loader.ordered(args['a'], args['a_scales'], output, args['w'], args['scales'],
                   args['ids'], args['experts'], args['count'], args['topk'], args['block'])
    return output


def run_o(adapter, args, torch):
    output = torch.zeros((args['m'] * args['topk'], args['n']), dtype=torch.float32, device=args['device'])
    adapter.ordered(args['a'], args['a_scales'], output, args['w'], args['scales'],
                    args['ids'], args['experts'], args['count'], args['topk'], args['block'])
    return output


def main():
    if os.environ.get('SPLITK_GPU_ADMITTED') != '1' or os.environ.get('CAMPAIGN_OWNED_RUNNER') != '1':
        raise RuntimeError('Exclusive guarded runner admission required')
    for key, value in (('VLLM_DSV4_MOE_DETERMINISTIC_SPLITK', '1'),
                       ('VLLM_DSV4_MOE_DETERMINISTIC_KCHUNK', '1'),
                       ('DSV4_SPLITK_O1_WORKSPACE_REUSE', '1')):
        if os.environ.get(key) != value:
            raise RuntimeError('O1 screen requires selector ' + key + '=' + value)
    for required in (HERE / 'dsv4_splitk_o1.py', HERE / 'dsv4_splitk_loader.py',
                     HERE / 'runtime' / RELATIVE, Path(os.environ['DSV4_SPLITK_LIBRARY'])):
        if not required.is_file():
            raise RuntimeError('O1 screen missing required file: ' + str(required))
    import numpy as np
    import torch
    _path_insert(ORIGINAL)
    _path_insert(HERE)
    from vllm.model_executor.layers.fused_moe.moe_align_block_size import moe_align_block_size
    import dsv4_splitk_loader as loader
    import dsv4_splitk_o1 as o1
    out = Path(os.environ['ARM_OUT'])
    report = dict(passed=False, warmup=WARMUP, repeats=REPEATS, timing_device=TIMING_DEVICE,
                  devices=[0, 1, 2, 3], results=[], pool_snapshots={},
                  library=os.environ['DSV4_SPLITK_LIBRARY'], library_sha256=sha(os.environ['DSV4_SPLITK_LIBRARY']),
                  o1_source_sha256=sha(HERE / 'dsv4_splitk_o1.py'),
                  loader_source_sha256=sha(HERE / 'dsv4_splitk_loader.py'),
                  candidate_helper_sha256=sha(HERE / 'runtime' / RELATIVE),
                  timing='Whole helper including caller output zero and each implementation actual allocation; '
                         'GPU event stream span and synchronized host wall; no profiler samples pooled.')
    if torch.cuda.device_count() != 4:
        raise RuntimeError('Screen requires exclusive four-V620 visibility')
    loader.load_library()
    adapter = o1.ModelAdapter(loader, lambda: torch)
    try:
        for device_id in report['devices']:
            device = torch.device('cuda', device_id)
            torch.cuda.set_device(device)
            if not torch.cuda.get_device_properties(device).gcnArchName.startswith('gfx1030'):
                raise RuntimeError('Unexpected GPU architecture')
            built = [build_case(torch, np, moe_align_block_size, device, case, i)
                     for i, case in enumerate(CASES)]
            for i, case in enumerate(CASES):
                args = built[i]
                s = run_s(loader, args, torch)
                o = run_o(adapter, args, torch)
                if not torch.isfinite(s).all().item() or not torch.isfinite(o).all().item():
                    raise RuntimeError('Non-finite output: ' + case['name'])
                if not torch.equal(s.view(torch.uint8), o.view(torch.uint8)):
                    raise RuntimeError('O1 bitwise mismatch vs split-K: ' + case['name'] +
                                       ' GPU' + str(device_id) + ' ' + json.dumps(first_difference(s, o)))
                # Stale-buffer safety: leave foreign data in the pooled scratch with a
                # different case, then re-run the target case and require equality.
                poison_index = (i + 1) % len(CASES)
                run_o(adapter, built[poison_index], torch)
                o_again = run_o(adapter, args, torch)
                if not torch.equal(s.view(torch.uint8), o_again.view(torch.uint8)):
                    raise RuntimeError('O1 stale-reuse mismatch: ' + case['name'] + ' GPU' + str(device_id))
                repeated = 0
                for _ in range(REPEATS):
                    if not torch.equal(s.view(torch.uint8), run_o(adapter, args, torch).view(torch.uint8)):
                        raise RuntimeError('O1 repeat mismatch: ' + case['name'] + ' GPU' + str(device_id))
                    repeated += 1
                row = dict(device=device_id, case=case['name'], m=args['m'], k=args['k'], n=args['n'],
                           e_local=args['e'], topk=args['topk'], block=args['block'],
                           sorted_capacity=args['sorted_capacity'], padded_count=args['padded'],
                           o1_bit_equal=True, stale_reuse_equal=True, repeats_completed=repeated)
                if device_id == TIMING_DEVICE:
                    row['statistics'] = paired_timing(loader, adapter, args, torch, case['name'])
                    row['pool_snapshot_after_timing'] = adapter.pool.snapshot()
                report['results'].append(row)
                report['pool_snapshots']['device%d' % device_id] = adapter.pool.snapshot()
                with (out / 'o1-screen-progress.jsonl').open('a') as stream:
                    stream.write(json.dumps(row) + '\n')
                print('SPLITK_O1_SCREEN', device_id, case['name'], 'PASS', flush=True)
            for built_case in built:
                built_case.clear()
            del built
            torch.cuda.empty_cache()
        snap = report['pool_snapshots']
        report['nonzero_reuse_all_devices'] = all(snap.get('device%d' % d, {}).get('pooled_calls', 0) > 0
                                                  for d in report['devices'])
        if not report['nonzero_reuse_all_devices']:
            raise RuntimeError('O1 pooling never hit on at least one device; screen inconclusive')
        report['passed'] = True
    except Exception as exc:
        report['error'] = repr(exc)
        raise
    finally:
        with (out / 'o1-screen.json').open('x') as stream:
            json.dump(report, stream, indent=2)
        verdict = dict(o1_bitwise=report['passed'],
                       o1_stale_reuse_safe=report['passed'],
                       o1_pooled_reuse_observed=report.get('nonzero_reuse_all_devices', False),
                       o1_paired_timing=bool(report['passed']))
        with (out / 'verdict.json').open('x') as stream:
            json.dump(verdict, stream, indent=2)
        for gate in ('o1_bitwise', 'o1_stale_reuse_safe', 'o1_pooled_reuse_observed', 'o1_paired_timing'):
            (out / (gate + '-execution.json')).write_text(
                json.dumps(dict(report='o1-screen.json', passed=bool(verdict[gate]))))


def paired_timing(loader, adapter, args, torch, name):
    for _ in range(WARMUP):
        run_s(loader, args, torch)
        run_o(adapter, args, torch)
    torch.cuda.synchronize()
    samples = {'S': [], 'O': []}
    for repeat in range(REPEATS):
        order = ('S', 'O') if repeat % 2 == 0 else ('O', 'S')
        for tag in order:
            torch.cuda.synchronize()
            begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start = time.perf_counter()
            begin.record()
            (run_s if tag == 'S' else run_o)(loader if tag == 'S' else adapter, args, torch)
            end.record()
            end.synchronize()
            samples[tag].append(dict(wall_ms=(time.perf_counter() - start) * 1000,
                                     stream_ms=begin.elapsed_time(end)))
    stats = {tag: {metric: summary([r[metric] for r in values]) for metric in ('wall_ms', 'stream_ms')}
             for tag, values in samples.items()}
    return dict(case=name, samples=samples, statistics=stats,
                helper_speedup_wall=stats['S']['wall_ms']['median'] / stats['O']['wall_ms']['median'],
                helper_speedup_stream=stats['S']['stream_ms']['median'] / stats['O']['stream_ms']['median'])


def _path_insert(path):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))


if __name__ == '__main__':
    main()
