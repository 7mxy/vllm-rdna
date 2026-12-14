"""CPU contract oracle and bounded native tests; no GPU imports in CPU mode."""
import argparse
import hashlib
import itertools
import json
import math
import os
from pathlib import Path

TREE = Path('<DATA>/dsv4-topk-tie-20261103')


def fixtures():
    return [
        ('counterexample', [0., 10., 10., 0., 10., 10.], 2),
        ('one_slot', [11., 12., 13., 8., 8., 8., 1.], 4),
        ('multiple_slots', [11., 8., 8., 8., 8., 8., 1.], 4),
        ('untied', [2., 9., 4., 7., 1., 8., 3.], 4),
        ('all_cutoff_fit', [9., 8., 8., 8., 1., 0.], 4),
        ('masked_inside', [12., -math.inf, 10., 10., 10., 10., -math.inf], 4),
        ('short_sentinel', [3., 2.], 4),
        ('empty_sentinel', [], 4),
        ('width512_offset_skip', [1.] * 514, 512),
        ('width512_one_slot', list(range(1022, 511, -1)) + [1., 1., 0.], 512),
    ]


def reference(scores, k):
    return sorted(range(len(scores)), key=lambda i: (-scores[i], i))[:k]


def repair(logits, start, end, selected, stride=1, old=False):
    """Scalar equivalent of repair's addressing/counting/rewrite, not HIP."""
    k = len(selected)
    valid = (lambda i: start <= i < end) if old else (lambda i: 0 <= i < end-start)
    address = (lambda i: i*stride) if old else (lambda i: (start+i)*stride)
    cutoff = min((logits[address(i)] for i in selected if valid(i)), default=math.inf)
    if not cutoff < math.inf:
        return list(selected)
    greater = sum(logits[i*stride] > cutoff for i in range(start, end))
    slots = k-greater
    if slots <= 0:
        return list(selected)
    dst = [j for j, i in enumerate(selected) if valid(i) and logits[address(i)] == cutoff]
    tied = [i for i in range(start, end) if logits[i*stride] == cutoff]
    if len(tied) <= slots or len(dst) != slots:
        return list(selected)
    result = list(selected)
    for j, packed in zip(dst, tied[:slots]):
        result[j] = packed if old else packed-start
    return result


def packed(scores, start, stride):
    # High poison outside [start,end) must never become a candidate.
    data = [1.e6] * ((start+len(scores)+7)*stride)
    for i, value in enumerate(scores):
        data[(start+i)*stride] = value
    return data


def check(scores, k, output, name):
    valid = [i for i in output if i != -1]
    assert len(output) == k, name
    assert len(valid) == min(k, len(scores)), (name, output)
    assert len(valid) == len(set(valid)), (name, output)
    assert all(0 <= i < len(scores) for i in valid), (name, output)
    assert set(valid) == set(reference(scores, k)), (name, output)


def cpu():
    source = (TREE/'csrc/libtorch_stable/sampler.cu').read_text()
    kernel = source.split('void repairTiedCutoffKernel', 1)[1].split('static bool dsv4DeterministicTopkEnabled', 1)[0]
    assert kernel.count('i >= 0 && i < rowLen') == 2
    assert kernel.count('(static_cast<int64_t>(rowStart) + i) * stride1') == 2
    assert 'chosen[rank] = i - rowStart;' in kernel
    cases = []
    for name, scores, k in fixtures():
        ref = reference(scores, k)
        if len(scores) <= k:
            selections = [list(range(len(scores))) + [-1]*(k-len(scores))]
        else:
            cutoff = scores[ref[-1]]
            above = [i for i, v in enumerate(scores) if v > cutoff]
            tied = [i for i, v in enumerate(scores) if v == cutoff]
            # All combinations for small rows; two extreme memberships for K512.
            choices = (list(itertools.combinations(tied, k-len(above))) if len(tied) < 10
                       else [tied[:k-len(above)], tied[-(k-len(above)):]])
            selections = [above+list(choice) for choice in choices]
        for start in (0, 1, 17, 1024):
            for stride in (1, 2):
                data = packed(scores, start, stride)
                for selection in selections:
                    for incoming in (selection, list(reversed(selection))):
                        output = repair(data, start, start+len(scores), incoming, stride)
                        check(scores, k, output, name)
                        valid = [i for i in output if i >= 0]
                        # Downstream maps local indices into request-specific KV storage.
                        assert [data[(start+i)*stride] for i in valid] == [scores[i] for i in valid]
                        assert [10000*start+i for i in valid] == [10000*start+i for i in output if i >= 0]
                        if len(scores) <= k or len(selections) == 1:
                            assert output == incoming, (name, 'untied/sentinel changed')
                        cases.append({'name': name, 'start': start, 'stride': stride})
    # Reproduce the exact legal native output used in the reported counterexample.
    data = [-999., 0., 10., 10., 0., 10., 10.]
    old = repair(data, 1, 7, [2, 5], old=True)
    fixed = repair(data, 1, 7, [2, 5])
    assert [data[1+i] for i in old] == [10., 0.]
    assert fixed == [1, 2] and [data[1+i] for i in fixed] == [10., 10.]
    # Invalid outputs are not a supported native input; confirm guards don't read them
    # and the dst-count safety gate does not invent a replacement.
    assert repair(data, 1, 7, [-1, 999999]) == [-1, 999999]
    return {'passed': True, 'cpu_scalar_cases': len(cases), 'fixtures': len(fixtures()),
            'row_starts': [0, 1, 17, 1024], 'strides': [1, 2],
            'counterexample': {'old': old, 'corrected': fixed,
                              'old_scores': [10, 0], 'corrected_scores': [10, 10]},
            'source_sha256': hashlib.sha256(source.encode()).hexdigest(),
            'scope': 'CPU scalar addressing/contract oracle plus source anchors; not native execution'}


def native():
    assert os.environ.get('CAMPAIGN_OWNED_RUNNER') == '1'
    assert os.environ.get('VLLM_DSV4_DETERMINISTIC_TOPK') == '1'
    import torch
    import vllm._C
    import vllm._C_stable_libtorch as stable
    assert Path(stable.__file__).resolve().parent == TREE/'vllm', stable.__file__
    torch.cuda.set_device(0)
    torch.set_num_threads(4)
    assert torch.cuda.get_device_properties(0).gcnArchName.startswith('gfx1030')
    cases = []
    # Each launch packs different request starts and repeated queries, with poisoned
    # out-of-window columns and nonunit stride separately exercised.
    for name, scores, k in fixtures():
        for stride in (1, 2):
            starts_cpu = [0, 1, 17, 1024] * 4
            width = 1024+len(scores)+8
            logits = torch.empty_strided((len(starts_cpu), width), (width*stride, stride),
                                        dtype=torch.float32, device='cuda')
            logits.fill_(1.e6)
            for row, start in enumerate(starts_cpu):
                if scores:
                    logits[row, start:start+len(scores)] = torch.tensor(scores, device='cuda')
            starts = torch.tensor(starts_cpu, dtype=torch.int32, device='cuda')
            ends = starts + len(scores)
            memberships = set()
            for repeat in range(4):
                indices = torch.full((len(starts_cpu), k), -777, dtype=torch.int32, device='cuda')
                torch.ops._C.top_k_per_row_prefill(logits, starts, ends, indices,
                    len(starts_cpu), logits.stride(0), logits.stride(1), k)
                output = indices.cpu().tolist()
                for row, selected in enumerate(output):
                    check(scores, k, selected, (name, stride, starts_cpu[row]))
                    memberships.add(tuple(sorted(i for i in selected if i >= 0)))
                    local = [i for i in selected if i >= 0]
                    actual = logits[row, starts_cpu[row] + torch.tensor(local, device='cuda', dtype=torch.long)].cpu().tolist()
                    assert actual == [scores[i] for i in local]
            assert len(memberships) == 1
            cases.append({'fixture': name, 'stride': stride, 'rows_checked': len(starts_cpu)*4,
                          'distinct_memberships': len(memberships), 'passed': True})
    return {'passed': True, 'cases': cases, 'native_rows_checked': sum(c['rows_checked'] for c in cases),
            'stable_extension_path': stable.__file__,
            'stable_extension_sha256': hashlib.sha256(Path(stable.__file__).read_bytes()).hexdigest()}


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--native', action='store_true')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = native() if args.native else cpu()
    with args.output.open('x') as stream:
        json.dump(result, stream, indent=2)
    print(json.dumps(result, indent=2), flush=True)
