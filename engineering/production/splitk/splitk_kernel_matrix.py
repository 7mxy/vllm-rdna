"""Guarded GPU-only bitwise gate: sealed helper versus one isolated prototype."""
import ast
import hashlib
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ORIGINAL = Path('/opt/deepseek-v41/host/projects/dsv4-fast-correct-dspark-20261104/runtime')
RELATIVE = Path('vllm/model_executor/layers/fused_moe/experts/rdna2_mxfp4_moe.py')
CASES = [
    dict(name='gate-up-c1', m=1, k=4096, n=4096, e=8, topk=6, block=1, route='random'),
    dict(name='gate-up-c4', m=4, k=4096, n=4096, e=8, topk=6, block=1, route='alternating'),
    dict(name='down-c1', m=6, k=2048, n=4096, e=8, topk=1, block=1, route='random'),
    dict(name='down-c4', m=24, k=2048, n=4096, e=8, topk=1, block=1, route='alternating'),
    dict(name='repro-E40', m=6, k=2048, n=4096, e=40, topk=1, block=1, route='random'),
    dict(name='tail128-block2', m=3, k=384, n=24, e=3, topk=2, block=2, route='random'),
    dict(name='tail128-block4-remote', m=4, k=640, n=1032, e=3, topk=2, block=4, route='remote'),
    dict(name='padding-block8', m=5, k=512, n=24, e=3, topk=2, block=8, route='one'),
    dict(name='remote-negative-blocks', m=4, k=512, n=24, e=3, topk=2, block=4, route='remote', keep_remote=True),
    dict(name='all-remote-zero', m=4, k=384, n=24, e=3, topk=2, block=4, route='remote_all'),
    dict(name='small-magnitude', m=4, k=1024, n=24, e=3, topk=2, block=2, route='random', magnitude=-40),
    dict(name='large-magnitude', m=4, k=1024, n=24, e=3, topk=2, block=4, route='random', magnitude=40),
    dict(name='signed-zeros', m=4, k=512, n=24, e=3, topk=2, block=2, route='one', zero=True),
    dict(name='cancellation-order', m=4, k=1024, n=24, e=3, topk=2, block=4, route='one', cancellation=True),
    dict(name='prefill512', m=512, k=4096, n=4096, e=4, topk=6, block=8, route='random'),
    dict(name='byte-storage-tail', m=4, k=384, n=24, e=3, topk=2, block=2, route='random', byte_storage=True),
]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    if os.environ.get('SPLITK_GPU_ADMITTED') != '1':
        raise RuntimeError('GPU matrix must run inside the sealed exclusive-lock runner')
    out = Path(os.environ['ARM_OUT'])
    iteration = int(os.environ.get('SPLITK_NUMERICAL_ITERATION', '0'))
    if iteration not in (0, 1):
        raise RuntimeError('Only one prototype and one numerical correction allowed')
    import numpy as np
    import torch
    sys.path.insert(0, str(ORIGINAL))
    from vllm import _custom_ops as ops
    from vllm.model_executor.layers.fused_moe.experts import rdna2_mxfp4_moe as reference
    from vllm.model_executor.layers.fused_moe.moe_align_block_size import moe_align_block_size
    sys.path.insert(0, str(HERE))
    from dsv4_splitk_loader import ordered
    tree = ast.parse((HERE / 'runtime' / RELATIVE).read_text())
    function = next(n for n in tree.body if isinstance(n, ast.FunctionDef)
                    and n.name == '_mxfp4_fp8_gemm_deterministic')
    namespace = dict(reference.__dict__)
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(HERE / 'runtime' / RELATIVE), 'exec'), namespace)
    prototype_helper = namespace[function.name]
    if torch.cuda.device_count() != 4:
        raise RuntimeError('Matrix requires exclusive four-V620 visibility')
    report = dict(prototype=1, focused_numerical_corrections_used=iteration,
        reference_helper_sha256=sha(ORIGINAL / RELATIVE),
        candidate_helper_sha256=sha(HERE / 'runtime' / RELATIVE),
        candidate_cu_sha256=sha(HERE / 'runtime/csrc/rocm/mxfp4_dot2_moe.cu'),
        library=os.environ['DSV4_SPLITK_LIBRARY'], library_sha256=sha(os.environ['DSV4_SPLITK_LIBRARY']),
        reference_extension_sha256=sha(ORIGINAL / 'vllm/_rocm_C.abi3.so'),
        cases=CASES, devices=[0, 1, 2, 3], repeats=5, results=[],
        contract='Positive-zero FP32 routed output; original helper ABI and whole 128-element K groups. CPU routing oracle is not a DOT arithmetic proof.', passed=False)
    with (out / 'matrix-plan.json').open('x') as stream:
        json.dump({k: v for k, v in report.items() if k != 'results'}, stream, indent=2)

    def first_difference(left, right):
        mismatch = left.contiguous().view(torch.int32) != right.contiguous().view(torch.int32)
        locations = mismatch.nonzero()
        if not locations.numel():
            return None
        index = tuple(int(i) for i in locations[0].tolist())
        return dict(index=list(index), reference_bits=int(left.contiguous().view(torch.int32)[index].item()) & 0xffffffff,
                    candidate_bits=int(right.contiguous().view(torch.int32)[index].item()) & 0xffffffff,
                    reference_value=repr(float(left[index].item())), candidate_value=repr(float(right[index].item())))

    try:
        for device_id in report['devices']:
            device = torch.device('cuda', device_id)
            torch.cuda.set_device(device)
            properties = torch.cuda.get_device_properties(device)
            if not properties.gcnArchName.startswith('gfx1030'):
                raise RuntimeError('Unexpected GPU architecture')
            for case in CASES:
                rng = np.random.default_rng(400 + CASES.index(case))
                m, k, n, e, topk, block = [case[key] for key in ('m', 'k', 'n', 'e', 'topk', 'block')]
                palette = np.array([0,128,1,129,16,144,32,160,48,176,56,184,64,192,80,208,96,224,112,240,126,254], dtype=np.uint8)
                a = torch.from_numpy(rng.choice(palette, size=(m, k))).to(device)
                a_scales = torch.from_numpy(rng.integers(124, 131, size=(m, k // 128), dtype=np.uint8)).to(device)
                if case.get('magnitude'):
                    a_scales = (a_scales.to(torch.int16) + case['magnitude']).to(torch.uint8)
                w = torch.from_numpy(rng.integers(0, 2**32, size=(e, k // 8, n), dtype=np.uint32)).to(device)
                scales = torch.from_numpy(rng.integers(113, 126, size=(e, k // 32, n), dtype=np.uint8)).to(device)
                if case.get('zero'):
                    a.fill_(128)
                if case.get('cancellation'):
                    a.fill_(56)  # E4M3 +1
                    a_scales.fill_(127)
                    for z, (negative, exponent) in enumerate(((False,143),(False,119),(True,143),(False,119))):
                        w[:, z*32:(z+1)*32].fill_(int('aaaaaaaa' if negative else '22222222', 16))
                        scales[:, z*8:(z+1)*8].fill_(exponent)
                global_e = e + (2 if case['route'].startswith('remote') else 0)
                if case['route'] == 'remote_all':
                    routes = np.full((m, topk), global_e - 1, dtype=np.int32)
                elif case['route'] == 'one':
                    routes = np.zeros((m, topk), dtype=np.int32)
                elif case['route'] == 'alternating':
                    routes = (np.arange(m * topk) % e).astype(np.int32).reshape(m, topk)
                else:
                    routes = rng.integers(0, global_e, size=(m, topk), dtype=np.int32)
                expert_map = torch.tensor(list(range(e)) + [-1] * (global_e - e), dtype=torch.int32, device=device)
                ids, experts, count = moe_align_block_size(
                    torch.from_numpy(routes).to(device), block, global_e, expert_map,
                    ignore_invalid_experts=not case.get('keep_remote', False))
                if case.get('byte_storage'):
                    w = w.view(torch.uint8)
                    a = a.view(torch.float8_e4m3fn)
                    a_scales = a_scales.view(torch.float8_e8m0fnu)
                    scales = scales.view(torch.float8_e8m0fnu)
                arguments = (a, a_scales, w, scales, ids, experts, count, topk, block, device)
                expected = torch.zeros((m * topk, n), dtype=torch.float32, device=device)
                os.environ['VLLM_DSV4_MOE_DETERMINISTIC_KCHUNK'] = '1'
                os.environ['VLLM_DSV4_MOE_DETERMINISTIC_SPLITK'] = '0'
                reference._mxfp4_fp8_gemm_deterministic(
                    ops.moe_mxfp4_fp8_gemm_rdna2, a, a_scales, expected, w, scales,
                    ids, experts, count, topk, block, device)
                actual = torch.zeros_like(expected)
                workspace = ordered(a, a_scales, actual, w, scales, ids, experts, count, topk, block)
                difference = first_difference(expected, actual)
                sorted_cpu, experts_cpu = ids.cpu().tolist(), experts.cpu().tolist()
                padded = int(count.item())
                active = [(slot, route) for slot, route in enumerate(sorted_cpu[:padded])
                          if 0 <= route < m * topk and experts_cpu[slot // block] >= 0]
                if len({route for slot, route in active}) != len(active):
                    raise RuntimeError('Alignment violated unique-writer contract')
                slots = torch.tensor([slot for slot, route in active], dtype=torch.long, device=device)
                routed = torch.tensor([route for slot, route in active], dtype=torch.long, device=device)
                partial_difference = None
                for z, k0 in enumerate(range(0, k, 256)):
                    k1 = min(k0 + 256, k)
                    part = torch.zeros_like(expected)
                    ops.moe_mxfp4_fp8_gemm_rdna2(
                        a[:, k0:k1].contiguous(), a_scales[:, k0//128:k1//128].contiguous(), part,
                        w[:, k0//8:k1//8].contiguous(), scales[:, k0//32:k1//32].contiguous(),
                        torch.empty(0, device=device), ids, experts, count, topk, block, False, 0)
                    mismatch = first_difference(part[routed], workspace[z, slots])
                    if mismatch is not None:
                        active_index = mismatch['index'][0]
                        partial_difference = dict(chunk=z, k_range=[k0,k1], slot=active[active_index][0],
                                                  route=active[active_index][1], **mismatch)
                        break
                row = dict(device=device_id, architecture=properties.gcnArchName, case=case['name'],
                    active_routes=len(active), padded_count=padded, sorted_capacity=ids.numel(),
                    workspace_bytes=workspace.numel()*4, first_difference=difference,
                    first_partial_difference=partial_difference, repeats_completed=0,
                    fp32_bit_equal=difference is None, partial_bit_equal=partial_difference is None)
                if difference is not None or partial_difference is not None:
                    report['results'].append(row)
                    raise RuntimeError('Unexplained bitwise mismatch: stop numerical gate')
                del workspace
                for repeat in range(report['repeats']):
                    trial = torch.zeros_like(expected)
                    os.environ['VLLM_DSV4_MOE_DETERMINISTIC_SPLITK'] = '1'
                    prototype_helper(ops.moe_mxfp4_fp8_gemm_rdna2, a, a_scales, trial, w, scales,
                                     ids, experts, count, topk, block, device)
                    if not torch.equal(expected.view(torch.uint8), trial.view(torch.uint8)):
                        row.update(repeat_difference=first_difference(expected, trial), repeat_failed=repeat)
                        report['results'].append(row)
                        raise RuntimeError('Repeated selector bitwise mismatch')
                    if not torch.equal(expected.to(torch.bfloat16).view(torch.uint8), trial.to(torch.bfloat16).view(torch.uint8)):
                        raise RuntimeError('BF16 boundary differs despite FP32 gate')
                    row['repeats_completed'] += 1
                report['results'].append(row)
                with (out / 'matrix-progress.jsonl').open('a') as stream:
                    stream.write(json.dumps(row) + '\n')
                print('SPLITK_BITWISE', device_id, case['name'], 'PASS', flush=True)
                del expected, actual, trial, a, a_scales, w, scales, ids, experts, count
                torch.cuda.empty_cache()
        report['passed'] = True
    except Exception as exc:
        report['error'] = repr(exc)
        raise
    finally:
        with (out / 'splitk-kernel-matrix.json').open('x') as stream:
            json.dump(report, stream, indent=2)
        with (out / 'verdict.json').open('x') as stream:
            json.dump(dict(kernel_bitwise=report['passed'], intermediate_partials=report['passed'],
                           repeated_determinism=report['passed']), stream, indent=2)


if __name__ == '__main__':
    main()
