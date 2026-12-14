"""CPU coordinate-contract tests and bounded native prefill-selector tests."""
import argparse
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import random

TREE = Path('<DATA>/dsv4-topk-tie-20261103')


def fixtures():
    cases = []
    for start in (0, 1, 37, 1024):
        for kind, values in (
            ('one_slot', [20.0] * 511 + [10.0] * 4 + [-5.0] * 509),
            ('multi_slot', [20.0] * 509 + [10.0] * 6 + [-5.0] * 509),
            ('untied', [float(1024 - i) for i in range(1024)]),
            ('masked', [20.0] * 510 + [float('-inf')] * 514),
            ('short', [3.0, 1.0, 2.0]),
            ('empty', []),
        ):
            cases.append(dict(name=f'{kind}_start{start}', start=start,
                              values=values, k=512, kind=kind))
    cases.append(dict(name='counterexample', start=1,
                      values=[0.0, 10.0, 10.0, 0.0, 10.0, 10.0],
                      k=2, kind='multi_slot'))
    return cases


def reference(values, k):
    return sorted(range(len(values)), key=lambda i: (-values[i], i))[:k]


def repair(packed, start, end, selected, old=False):
    # Scalar model of the kernel's reads, counts, guards and ordered writeback.
    def valid(i):
        return start <= i < end if old else 0 <= i < end - start

    def address(i):
        return i if old else start + i

    scores = [packed[address(i)] for i in selected if valid(i)]
    cutoff = min(scores, default=math.inf)
    if not cutoff < math.inf:
        return selected.copy()
    greater = sum(packed[i] > cutoff for i in range(start, end))
    slots = len(selected) - greater
    if slots <= 0:
        return selected.copy()
    dst = [j for j, i in enumerate(selected)
           if valid(i) and packed[address(i)] == cutoff]
    tied = [i for i in range(start, end) if packed[i] == cutoff]
    if len(tied) <= slots or len(dst) != slots:
        return selected.copy()
    result = selected.copy()
    for j, i in zip(dst, tied[:slots]):
        result[j] = i if old else i - start
    return result


def check_output(case, output):
    values, k = case['values'], case['k']
    valid = [i for i in output if i != -1]
    assert len(output) == k
    assert len(valid) == min(len(values), k)
    assert len(set(valid)) == len(valid)
    assert all(0 <= i < len(values) for i in valid)
    assert set(valid) == set(reference(values, k)), (case['name'], valid)
    # Existing downstream mapping uses local index + gathered request base.
    base = 200000 + case['start'] * 7
    mapped = [base + i for i in valid]
    expected = {base + i for i in reference(values, k)}
    assert set(mapped) == expected
    packed = [9999.0] * case['start'] + values + [9999.0] * 8
    assert [packed[case['start'] + i] for i in valid] == [values[i] for i in valid]


def cpu(out):
    source = (TREE / 'csrc/libtorch_stable/sampler.cu').read_text()
    body = source.split('void repairTiedCutoffKernel(', 1)[1].split(
        'static bool dsv4DeterministicTopkEnabled()', 1)[0]
    assert body.count('i >= 0 && i < rowLen') == 2
    assert body.count('(static_cast<int64_t>(rowStart) + i) * stride1') == 2
    assert 'chosen[rank] = i - rowStart;' in body
    assert "value != nullptr && value[0] == '1'" in source
    cases = fixtures()
    rng = random.Random(1752)
    checks = 0
    for case in cases:
        values, k, start = case['values'], case['k'], case['start']
        expected = reference(values, k)
        packed = [9999.0] * start + values + [9999.0] * 8
        for repeat in range(32):
            if len(values) <= k:
                selected = list(range(len(values))) + [-1] * (k - len(values))
            else:
                cutoff = values[expected[-1]]
                selected = [i for i, v in enumerate(values) if v > cutoff]
                ties = [i for i, v in enumerate(values) if v == cutoff]
                rng.shuffle(ties)
                selected += ties[:k - len(selected)]
                rng.shuffle(selected)
            fixed = repair(packed, start, start + len(values), selected)
            check_output(case, fixed)
            if len(values) <= k or case['kind'] == 'untied':
                assert fixed == selected  # exact output-slot/sentinel preservation
            else:
                cutoff = values[expected[-1]]
                assert all(fixed[j] == i for j, i in enumerate(selected)
                           if values[i] > cutoff)
            checks += 1
    counter = cases[-1]
    packed = [-999.0] + counter['values']
    original = [2, 5]
    broken = repair(packed, 1, 7, original, old=True)
    fixed = repair(packed, 1, 7, original)
    assert broken == [2, 3] and fixed == [1, 2]
    assert [packed[1+i] for i in broken] == [10.0, 0.0]
    assert [packed[1+i] for i in fixed] == [10.0, 10.0]
    # Exhaust every legal tied membership and output order for the small case.
    tied = [1, 2, 4, 5]
    for pair in itertools.permutations(tied, 2):
        check_output(counter, repair(packed, 1, 7, list(pair)))
        checks += 1
    # Invalid local IDs are guarded; this repair does not sanitize corrupt output.
    for invalid in (-99, -1, 6, 99999):
        selected = [1, invalid]
        assert repair(packed, 1, 7, selected) == selected
        checks += 1
    result = dict(status='passed', fixture_count=len(cases), checks=checks,
                  source_sha256=hashlib.sha256(source.encode()).hexdigest(),
                  counterexample=dict(native=original, old_output=broken,
                                      old_scores=[10, 0], fixed_output=fixed,
                                      fixed_scores=[10, 10]),
                  scope='CPU scalar contract model plus source guards; not HIP execution')
    out.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result), flush=True)


def native(out):
    assert os.environ.get('CAMPAIGN_OWNED_RUNNER') == '1'
    import torch
    import vllm._C_stable_libtorch as extension
    assert Path(extension.__file__).resolve().is_relative_to(TREE)
    flag = os.environ['VLLM_DSV4_DETERMINISTIC_TOPK']
    torch.cuda.set_device(0)
    assert torch.cuda.get_device_properties(0).gcnArchName.startswith('gfx1030')
    rows = fixtures()
    result = dict(flag=flag, extension_path=extension.__file__,
                  extension_sha256=hashlib.sha256(Path(extension.__file__).read_bytes()).hexdigest(),
                  layouts=[])
    # Mixed rows in one launch: row offsets and output slots must remain separate.
    for stride1 in (1, 2):
        for k in (512, 2):
            cases = [c for c in rows if c['k'] == k]
            cols = max(c['start'] + len(c['values']) for c in cases) + 8
            nrows = len(cases)
            stride0 = cols * stride1 + 16
            logits = torch.empty_strided((nrows, cols), (stride0, stride1),
                                         dtype=torch.float32, device='cuda')
            logits.fill_(9999.0)  # poison columns outside the causal/request bounds
            for row, case in enumerate(cases):
                start = case['start']
                logits[row, start:start+len(case['values'])] = torch.tensor(
                    case['values'], dtype=torch.float32, device='cuda')
            starts = torch.tensor([c['start'] for c in cases], dtype=torch.int32, device='cuda')
            ends = torch.tensor([c['start'] + len(c['values']) for c in cases],
                                dtype=torch.int32, device='cuda')
            memberships = [set() for _ in cases]
            for repeat in range(32):
                selected = torch.full((nrows, k), -777, dtype=torch.int32, device='cuda')
                torch.ops._C.top_k_per_row_prefill(logits, starts, ends, selected,
                                                  nrows, stride0, stride1, k)
                actual = selected.cpu().tolist()
                for row, (case, ids) in enumerate(zip(cases, actual)):
                    valid = [i for i in ids if i != -1]
                    assert len(ids) == k and len(valid) == min(len(case['values']), k)
                    assert len(set(valid)) == len(valid)
                    assert all(0 <= i < len(case['values']) for i in valid)
                    expected = reference(case['values'], k)
                    assert sorted(case['values'][i] for i in valid) == sorted(
                        case['values'][i] for i in expected)
                    if flag == '1':
                        check_output(case, ids)
                    memberships[row].add(tuple(sorted(valid)))
            result['layouts'].append(dict(stride1=stride1, stride0=stride0, k=k,
                rows=[dict(name=c['name'], distinct_memberships=len(m),
                           membership=list(next(iter(m))) if len(m) == 1 else None)
                      for c, m in zip(cases, memberships)]))
    result['status'] = 'passed'
    out.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(dict(native_contract='passed', flag=flag,
                          layouts=len(result['layouts']), cases=len(rows))), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--native', action='store_true')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    (native if args.native else cpu)(args.output)
