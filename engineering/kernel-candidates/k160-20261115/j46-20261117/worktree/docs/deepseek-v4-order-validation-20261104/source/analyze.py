"""Reuse strict saved receipt validation; distinguish native from consumed order."""
from collections import Counter
import importlib.util
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CAPTURE = Path('<CAPTURE>')
spec = importlib.util.spec_from_file_location('strict_baseline_analysis', ROOT / 'firstdiv-20261103/analyze_pair.py')
b = importlib.util.module_from_spec(spec)
spec.loader.exec_module(b)
b.HERE = CAPTURE
b.STAGES.update(consumed_membership=5, consumed_order=6)


def main():
    am, a, av, ac = b.load(0)
    zm, z, zv, zc = b.load(1)
    assert am['requests'][0]['token_ids'] == zm['requests'][0]['token_ids']
    effective, native = b.Earliest(30), b.Earliest(12)
    counts, operands, compared = Counter(), [], 0
    for key in sorted(a.keys() & z.keys(), key=lambda k: (k[3], k[2], k[0], k[1], k[4])):
        kind, rank, layer, chunk, first, end = key
        xp, yp = a[key], z[key]
        x, y = json.loads(xp.read_text()), json.loads(yp.read_text())
        if kind == 'consumed':
            for h in (x, y):
                assert h['actual_canonical_flag'] and h['all_rows_sorted'] and h['invalid_indices'] == 0
                assert 0 <= h['consumed_nnz'] <= h['allocated_capacity']
            fields = ('scale', 'kv_dtype', 'kv_workspace_shape', 'kv_workspace_stride',
                      'kv_union_ids_sha256', 'kv_union_shape', 'kv_union_sha256',
                      'sink_dtype', 'sink_shape', 'sink_sha256')
            different = [field for field in fields if x[field] != y[field]]
            if different:
                operands.append(dict(rank=rank, layer=layer, chunk_start=chunk, different=different))
        if kind == 'indexer':
            for field in ('score_starts', 'score_ends', 'score_shape', 'selection_shape', 'q_shape', 'k_shape'):
                assert x[field] == y[field], (key, field)
        ax, ay = b.array_specs(x, kind), b.array_specs(y, kind)
        assert ax.keys() == ay.keys()
        arrays = {}
        for stage in ax:
            sx, sy = ax[stage], ay[stage]
            assert sx['dtype'] == sy['dtype'] and sx['shape'] == sy['shape'], (key, stage)
            left = b.checked(xp.parent / sx['file'], sx)
            right = b.checked(yp.parent / sy['file'], sy)
            assert len(left) == len(right) == (end - first) * 32
            arrays[stage] = (left, right)
        for stage, (left, right) in arrays.items():
            compared += end - first
            if left == right:
                continue
            differing = [row for row in range(end - first)
                         if left[row * 32:(row + 1) * 32] != right[row * 32:(row + 1) * 32]]
            counts['%s:L%d:%s' % (kind, layer, stage)] += len(differing)
            examples = differing[:3]
            if kind == 'indexer' and stage == 'selection':
                # Native order is deliberately not modified by a consumer-only fix.
                for row in examples:
                    native.add(dict(kind=kind, rank=rank, layer=layer, position=first + row,
                        tensor=stage, chunk_start=chunk, left_header=str(xp), right_header=str(yp)))
                ml, mr = arrays['membership']
                examples = [row for row in differing if ml[row * 32:(row + 1) * 32] !=
                            mr[row * 32:(row + 1) * 32]][:3]
            for row in examples:
                effective.add(dict(kind=kind, rank=rank, layer=layer, position=first + row,
                    tensor=stage, dtype=ax[stage]['dtype'], shape=ax[stage]['shape'],
                    chunk_start=chunk, left_header=str(xp), right_header=str(yp),
                    left_sha256=left[row * 32:(row + 1) * 32].hex(),
                    right_sha256=right[row * 32:(row + 1) * 32].hex()))
    for key in av.keys() & zv.keys():
        rank, layer, pos, stage, chunk = key
        xp, yp = av[key], zv[key]
        x, y = json.loads(xp.read_text()), json.loads(yp.read_text())
        assert x['dtype'] == y['dtype'] and x['shape'] == y['shape']
        left, right = b.checked(xp.with_suffix('.bin'), x), b.checked(yp.with_suffix('.bin'), y)
        if left != right:
            effective.add(dict(kind='sample', rank=rank, layer=layer, position=pos,
                tensor=stage, chunk_start=chunk, dtype=x['dtype'], shape=x['shape'],
                left_header=str(xp), right_header=str(yp)))

    def block(kind, rank, pos):
        matches = [key for key in a.keys() & z.keys()
                   if key[0] == kind and key[1] == rank and key[2] == 2 and key[4] <= pos < key[5]]
        assert len(matches) == 1, (kind, rank, pos, matches)
        key = matches[0]
        return key, [json.loads(p.read_text()) for p in (a[key], z[key])], [a[key], z[key]]

    def equal_row(kind, stage, rank, pos):
        key, hs, ps = block(kind, rank, pos)
        values = []
        for h, p in zip(hs, ps):
            item = b.array_specs(h, kind)[stage]
            data = b.checked(p.parent / item['file'], item)
            row = pos - key[4]
            values.append(data[row * 32:(row + 1) * 32])
        return values[0] == values[1]

    targets = []
    for pos in (2051, 47201):
        for rank in range(4):
            _, hs, _ = block('consumed', rank, pos)
            _, idx, _ = block('indexer', rank, pos)
            r = dict(layer=2, rank=rank, position=pos,
                actual_canonical_flag=all(h['actual_canonical_flag'] for h in hs),
                native_q_identical=equal_row('indexer', 'q', rank, pos),
                native_scores_identical=equal_row('indexer', 'scores', rank, pos),
                native_membership_identical=equal_row('indexer', 'membership', rank, pos),
                native_order_identical=equal_row('indexer', 'selection', rank, pos),
                indexer_k_identical=idx[0]['k_sha256'] == idx[1]['k_sha256'],
                indexer_k_scale_identical=idx[0]['k_scale_sha256'] == idx[1]['k_scale_sha256'],
                consumed_order_identical=equal_row('consumed', 'consumed_order', rank, pos),
                consumed_membership_identical=equal_row('consumed', 'consumed_membership', rank, pos),
                q_ready_identical=equal_row('q_ready', 'q_ready', rank, pos),
                mqa_out_identical=equal_row('mqa_out', 'mqa_out', rank, pos))
            for stage in ('attn_indices_ordered', 'attn_indices_sorted', 'attn_kv_ordered', 'attn_kv_sorted', 'attn_sink'):
                matches = [key for key in av.keys() & zv.keys() if key[:4] == (rank, 2, pos, stage)]
                assert len(matches) == 1, (rank, pos, stage)
                key = matches[0]
                lh, rh = json.loads(av[key].read_text()), json.loads(zv[key].read_text())
                left, right = b.checked(av[key].with_suffix('.bin'), lh), b.checked(zv[key].with_suffix('.bin'), rh)
                r[stage + '_identical'] = left == right and lh['dtype'] == rh['dtype'] and lh['shape'] == rh['shape']
                r['scale_identical'] = lh['metadata']['scale'] == rh['metadata']['scale']
            r['attention_operands_identical'] = all(r[name] for name in
                ('q_ready_identical', 'attn_indices_ordered_identical', 'attn_kv_ordered_identical',
                 'attn_sink_identical', 'scale_identical'))
            targets.append(r)
    original = [r for r in targets if r['position'] == 2051]
    local = all(r['actual_canonical_flag'] and r['consumed_order_identical'] and
                r['attention_operands_identical'] and r['mqa_out_identical'] for r in original)
    responses = [json.loads((HERE / 'paired-order20261104' / ('request-%d.json' % i)).read_text()) for i in range(2)]
    baseline = []
    for i in range(2):
        r = json.loads((ROOT / 'firstdiv-20261103/paired-firstdiv1' / ('request-%d.json' % i)).read_text())
        baseline.append(r['ended'] - r['started'])
    ttft = [r['ttft_seconds'] for r in responses]
    result = dict(coverage=[ac, zc], compared_fingerprint_rows=compared,
        original_boundary=dict(layer=2, position=2051, ranks=list(range(4))),
        order_correction_locally_validated=local,
        first_native_internal_difference=native.rows[0] if native.rows else None,
        first_effective_difference=effective.rows[0] if effective.rows else None,
        effective_differences=effective.rows, difference_counts=dict(sorted(counts.items())),
        targets=targets, attention_operand_chunk_differences=operands[:20],
        retrieval=[dict(request=i, expected_code=r['expected_code'], recovered=r['expected_code_present'],
            exact_code=r['exact_code'], text=r['response']['choices'][0]['text']) for i, r in enumerate(responses)],
        latency=dict(baseline_first_token_request_seconds=baseline, corrected_ttft_seconds=ttft,
            mean_change_percent=((sum(ttft) / sum(baseline)) - 1) * 100,
            caveat='Two requests per configuration; heavy capture, extra consumer/KV checks, different capture volume, natural decoding and stream timing. Not a throughput qualification.'),
        qualification=False)
    (HERE / 'analysis.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(dict(local_order_validated=local, first_effective_difference=result['first_effective_difference'],
        retrieval=result['retrieval'], latency=result['latency']), indent=2))


if __name__ == '__main__':
    main()
