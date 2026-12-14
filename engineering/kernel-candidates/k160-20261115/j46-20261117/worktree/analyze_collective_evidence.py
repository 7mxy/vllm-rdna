"""CPU-only all-rank operand/reference audit of preserved collective captures."""
import argparse
import collections
import hashlib
import json
from pathlib import Path

import torch

from analyze_target_stages import difference
from canonical_moe_reduce import ordered_sum
from inspect_physkv_provenance import ROOT, HERE


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('revision')
    parser.add_argument('--attention', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(4)
    stages = (['attn_collective_input', 'attn_collective_legacy', 'attn_collective_fixed']
              if args.attention else ['collective0_input', 'collective0_output'])
    rows = collections.defaultdict(lambda: collections.defaultdict(dict))
    for path in sorted((ROOT / ('kernel-' + args.revision + '-T') / 'moe-substages').glob('stage-*.pt')):
        packet = torch.load(path, map_location='cpu', weights_only=True)
        if packet['stage'] not in stages:
            continue
        for offset, source in enumerate(packet['selected_rows']):
            request = next(i for i, (start, end) in enumerate(zip(
                packet['query_boundaries'], packet['query_boundaries'][1:])) if start <= source < end)
            start = packet['query_boundaries'][request]
            history = packet['histories'][request]['accepted_prefix'] + packet['input_ids'][start:source].tolist()
            digest = hashlib.sha256(json.dumps(history).encode()).hexdigest()
            assert digest == packet['input_prefix_sha256'][source]
            assert len(history) == int(packet['positions'][source])
            key = (packet['batch_sequence'], packet['layer'], source)
            entry = dict(value=packet['values'][offset], phase=packet['phase'],
                         identity=(packet['layer'], len(history), int(packet['input_ids'][source]), digest),
                         packet=path.name)
            assert packet['rank'] not in rows[key][packet['stage']]
            rows[key][packet['stage']][packet['rank']] = entry
    records = []
    identities = collections.defaultdict(list)
    for key, captured in sorted(rows.items()):
        assert set(captured) == set(stages), (key, set(captured))
        assert all(set(captured[stage]) == {0, 1, 2, 3} for stage in stages), key
        operands = [captured[stages[0]][rank]['value'] for rank in range(4)]
        identity = captured[stages[0]][0]['identity']
        assert all(row['identity'] == identity for stage in stages for row in captured[stage].values())
        reference = ordered_sum(torch.stack(operands), 1, 4)[0]
        real_reference = torch.stack(operands).double().sum(0)
        record = dict(batch_sequence=key[0], layer=key[1], slot=key[2],
                      phase=captured[stages[0]][0]['phase'], identity=identity,
                      dtype=str(reference.dtype), outputs={})
        for stage in stages[1:]:
            record['outputs'][stage] = [dict(rank=rank,
                vs_rank_order=difference(reference, captured[stage][rank]['value']),
                max_abs_vs_fp64=float((captured[stage][rank]['value'].double()-real_reference).abs().max()),
                bf16_vs_rank_order=difference(reference.to(torch.bfloat16), captured[stage][rank]['value'].to(torch.bfloat16)))
                for rank in range(4)]
        records.append(record)
        identities[identity].append((key, captured))
    comparisons = []
    for identity, matches in identities.items():
        reference = next((row for row in matches if row[1][stages[0]][0]['phase'] == 'StageC1'), None)
        assert reference is not None, identity
        for key, captured in matches:
            if captured[stages[0]][0]['phase'] == 'StageC1':
                continue
            comparisons.append(dict(identity=identity, batch_sequence=key[0], slot=key[2],
                stages={stage: [difference(reference[1][stage][rank]['value'], captured[stage][rank]['value'])
                                for rank in range(4)] for stage in stages}))
    summary = dict(rows=len(records), comparisons=len(comparisons),
        all_rank_complete=bool(records),
        c1_c4={stage: dict(total=len(comparisons)*4,
            equal=sum(item['stages'][stage][rank]['equal'] for item in comparisons for rank in range(4)),
            max_abs=max((item['stages'][stage][rank]['max_abs'] for item in comparisons for rank in range(4)), default=0))
            for stage in stages},
        reference={stage: dict(total=len(records)*4,
            equal=sum(item['outputs'][stage][rank]['vs_rank_order']['equal'] for item in records for rank in range(4)),
            bf16_equal=sum(item['outputs'][stage][rank]['bf16_vs_rank_order']['equal'] for item in records for rank in range(4)),
            max_abs=max((item['outputs'][stage][rank]['vs_rank_order']['max_abs'] for item in records for rank in range(4)), default=0))
            for stage in stages[1:]})
    target = HERE / 'local-evidence' / (args.revision + ('-attention' if args.attention else '-moe') + '-allrank-reference-v1.json')
    with target.open('x') as stream:
        json.dump(dict(summary=summary, records=records, comparisons=comparisons,
            scope='CPU all-rank operands and sequential original-precision reference; not full-model qualification'), stream, indent=2)
    print(json.dumps(dict(summary=summary, evidence=str(target)), indent=2))


if __name__ == '__main__':
    main()
