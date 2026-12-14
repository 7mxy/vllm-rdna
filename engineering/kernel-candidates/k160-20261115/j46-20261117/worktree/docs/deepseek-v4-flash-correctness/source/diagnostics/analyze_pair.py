"""Streaming comparison at identical real request/layer/rank/position contexts."""
from collections import Counter
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
STAGES = {'hidden': 0, 'residual': 0, 'post_mix': 0, 'res_mix': 0,
          'layer_input_hidden': 1, 'attn_in': 2, 'q_ready': 3,
          'q': 3, 'q_scale': 3, 'weights': 3, 'scores': 4,
          'membership': 5, 'selection': 6, 'mqa_out': 7,
          'wo_b_out': 8, 'attn_out': 9, 'ffn_in': 10,
          'ffn_out': 11, 'layer_output': 12}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':')).encode()


def checked(path, item):
    data = path.read_bytes()
    if sha(data) != item['sha256']:
        raise ValueError('Payload checksum mismatch: ' + str(path))
    return data


def order(d):
    return (d['chunk_start'], d['layer'], STAGES.get(d['tensor'], 100),
            d['position'], d['rank'], d['tensor'])


class Earliest:
    def __init__(self, limit):
        self.limit, self.rows = limit, []

    def add(self, detail):
        self.rows.append(detail)
        self.rows.sort(key=order)
        del self.rows[self.limit:]


def load(index):
    root = HERE / ('capture-%d' % index)
    m = json.loads((root / 'manifest.json').read_text())
    fixture = m['requests'][0]
    receipts, seen = {}, {rank: set() for rank in m['ranks']}
    for path in root.glob('forward-*.json'):
        r = json.loads(path.read_text())
        assert r['execution'] == m['execution'] and r['request_ids'] == [fixture['id']]
        assert r['starts'] == [0, len(r['positions'])]
        assert r['positions'] == list(range(r['positions'][0], r['positions'][-1] + 1))
        assert r['tokens'] == [fixture['token_ids'][p] for p in r['positions']]
        assert not seen[r['rank']].intersection(r['positions'])
        seen[r['rank']].update(r['positions'])
        receipts[(r['rank'], r['step'])] = r
    blocks, samples = {}, {}
    for path in (root / 'allrows').glob('*.json'):
        h = json.loads(path.read_text())
        execution, rank, step, layer = h['key']
        r = receipts[(rank, step)]
        assert execution == m['execution'] and h['receipt_sha256'] == sha(canonical(r))
        assert h['nrows'] == len(r['positions'])
        positions = r['positions']
        key = ('boundary', rank, layer, positions[0], positions[0], positions[-1] + 1)
        assert key not in blocks
        blocks[key] = path
    for path in (root / 'row_fingerprints').glob('*.json'):
        h = json.loads(path.read_text())
        rank, step, layer = h['rank'], h['step'], h['layer']
        r = receipts[(rank, step)]
        assert h['execution'] == m['execution'] and h['receipt_sha256'] == sha(canonical(r))
        start, end = h['token_start'], h['token_end']
        assert h['positions'] == r['positions'][start:end] and h['request_ids'] == r['request_ids']
        positions = h['positions']
        key = (h['stage'], rank, layer, r['positions'][0], positions[0], positions[-1] + 1)
        assert key not in blocks
        blocks[key] = path
    for folder in (root, root / 'operations'):
        for path in folder.glob('*.json'):
            if path.name == 'manifest.json' or path.name.startswith('forward-'):
                continue
            h = json.loads(path.read_text())
            if 'key' not in h or len(h['key']) != 6 or not h.get('present', True):
                continue
            execution, rank, req, layer, position, stage = h['key']
            assert execution == m['execution'] and req == fixture['id']
            r = receipts[(rank, h['step'])]
            assert r['positions'][h['row']] == position
            # The legacy operation hook runs before attention.py's no-indexer
            # guard and can expose unused shared storage on dense/HCA layers.
            # Only the actual indexer capture point proves selected indices.
            if stage == 'topk_indices':
                continue
            key = (rank, layer, position, stage, r['positions'][0])
            assert key not in samples
            samples[key] = path
    counts = Counter(key[0] for key in blocks)
    expected_boundaries = len(receipts) * 43
    coverage = dict(real_positions={str(rank): len(p) for rank, p in seen.items()},
        last_position={str(rank): max(p) if p else None for rank, p in seen.items()},
        full_prompt_receipts=all(p == set(range(len(fixture['token_ids']))) for p in seen.values()),
        receipts=len(receipts), blocks=dict(counts), sampled_records=len(samples),
        expected_boundary_blocks=expected_boundaries,
        complete_boundary_blocks=counts['boundary'] == expected_boundaries)
    return m, blocks, samples, coverage


def array_specs(header, kind):
    if kind == 'boundary':
        return {name: dict(file=item['digest_file'], sha256=item['sha256'],
            dtype=item['dtype'], shape=item['row_shape'], stride=item['source_stride'])
            for name, item in header['components'].items() if item['present']}
    result = {}
    for name, item in header['arrays'].items():
        dtype = header.get('dtype', header.get(name + '_dtype'))
        shape = header.get('shape', header.get(name + '_shape'))
        if name == 'scores':
            dtype, shape = header['score_dtype'], header['score_shape']
        if name == 'membership':
            dtype, shape = header['selection_dtype'], header['selection_shape']
        result[name] = dict(item, dtype=dtype, shape=shape)
    return result


def main():
    am, a, av, ac = load(0)
    zm, z, zv, zc = load(1)
    assert am['requests'][0]['token_ids'] == zm['requests'][0]['token_ids']
    earliest, sampled, indexers, key_changes = Earliest(30), Earliest(20), Earliest(12), Earliest(12)
    counts, compared_rows, compared_blocks = Counter(), 0, 0
    for key in sorted(a.keys() & z.keys(), key=lambda k: (k[3], k[2], k[0], k[1], k[4])):
        kind, rank, layer, chunk_start, first, end = key
        xp, yp = a[key], z[key]
        x, y = json.loads(xp.read_text()), json.loads(yp.read_text())
        if kind == 'indexer':
            for field in ('score_starts', 'score_ends', 'score_shape', 'selection_shape', 'q_shape', 'k_shape'):
                assert x[field] == y[field], (key, field)
            if x['k_sha256'] != y['k_sha256'] or x['k_scale_sha256'] != y['k_scale_sha256']:
                key_changes.add(dict(rank=rank, layer=layer, position=first, tensor='k',
                    chunk_start=chunk_start, k_identical=x['k_sha256'] == y['k_sha256'],
                    k_scale_identical=x['k_scale_sha256'] == y['k_scale_sha256']))
        ax, ay = array_specs(x, kind), array_specs(y, kind)
        assert ax.keys() == ay.keys(), key
        arrays = {}
        candidate_rows = set()
        for stage in ax:
            sx, sy = ax[stage], ay[stage]
            assert sx['dtype'] == sy['dtype'] and sx['shape'] == sy['shape'], (key, stage)
            if kind == 'boundary':
                assert sx['stride'] == sy['stride']
            xd = checked(xp.parent / sx['file'], sx)
            yd = checked(yp.parent / sy['file'], sy)
            assert len(xd) == len(yd) == (end - first) * 32
            arrays[stage] = xd, yd
            compared_rows += end - first
            if xd == yd:
                continue
            unequal, examples = 0, []
            for row in range(end - first):
                if xd[row * 32:(row + 1) * 32] == yd[row * 32:(row + 1) * 32]:
                    continue
                unequal += 1
                if len(examples) < 3:
                    examples.append(row)
            counts['%s:L%d:%s' % (kind, layer, stage)] += unequal
            candidate_rows.update(examples)
            for row in examples:
                earliest.add(dict(kind=kind, rank=rank, layer=layer, position=first + row,
                    tensor=stage, dtype=sx['dtype'], shape=sx['shape'], chunk_start=chunk_start,
                    chunk_position_start=first, row_in_chunk=row,
                    left_sha256=xd[32 * row:32 * (row + 1)].hex(),
                    right_sha256=yd[32 * row:32 * (row + 1)].hex(),
                    left_header=str(xp), right_header=str(yp)))
        if kind == 'indexer':
            for row in sorted(candidate_rows)[:3]:
                example = dict(rank=rank, layer=layer, position=first + row,
                    chunk_start=chunk_start, tensor='scores')
                for stage in ('q', 'weights', 'scores', 'membership', 'selection'):
                    xd, yd = arrays[stage]
                    example[stage + '_identical'] = xd[32 * row:32 * (row + 1)] == yd[32 * row:32 * (row + 1)]
                if example['scores_identical'] and not example['membership_identical']:
                    example['classification'] = 'identical_scores_different_membership'
                elif example['scores_identical'] and example['membership_identical'] and not example['selection_identical']:
                    example['classification'] = 'identical_scores_and_membership_different_order'
                elif not example['scores_identical']:
                    example['classification'] = 'different_scores_trace_inputs_not_selector'
                else:
                    example['classification'] = 'input_difference_without_score_difference'
                indexers.add(example)
        compared_blocks += 1
    for key in av.keys() & zv.keys():
        rank, layer, position, stage, chunk_start = key
        xp, yp = av[key], zv[key]
        x, y = json.loads(xp.read_text()), json.loads(yp.read_text())
        assert x['dtype'] == y['dtype'] and x['shape'] == y['shape']
        xd, yd = checked(xp.with_suffix('.bin'), x), checked(yp.with_suffix('.bin'), y)
        assert len(xd) == len(yd) == x['bytes'] == y['bytes']
        if xd != yd:
            detail = dict(kind='sample', rank=rank, layer=layer, position=position, tensor=stage,
                dtype=x['dtype'], shape=x['shape'], chunk_start=chunk_start,
                left_header=str(xp), right_header=str(yp),
                left_payload=str(xp.with_suffix('.bin')), right_payload=str(yp.with_suffix('.bin')),
                left_sha256=x['sha256'], right_sha256=y['sha256'])
            sampled.add(detail)
            earliest.add(detail)
    first = earliest.rows[0] if earliest.rows else None
    if first is None:
        cause = 'No numerical/index-selection divergence confirmed in comparable captured rows'
    elif first['tensor'] in ('hidden', 'residual', 'layer_input_hidden', 'post_mix', 'res_mix'):
        cause = 'upstream_execution_before_this_layer_indexer'
    elif first['tensor'] in ('q', 'q_scale', 'weights', 'q_ready'):
        cause = 'selector_or_attention_input_producer_not_selection'
    elif first['tensor'] == 'scores':
        cause = 'different_scores_requires_input_and_key_producer_trace'
    elif first['tensor'] == 'membership':
        cause = 'selection_membership; confirm identical scores in indexer_examples'
    elif first['tensor'] == 'selection':
        cause = 'selection_order; confirm identical scores and membership in indexer_examples'
    elif first['tensor'] in ('ffn_in', 'ffn_out', 'layer_output'):
        cause = 'upstream_FFN_or_layer_execution_not_indexer'
    elif first['tensor'] in ('wo_b_out', 'attn_out'):
        cause = 'attention_output_projection_or_its_input_producer'
    else:
        cause = 'attention_output_or_uncaptured_attention_operand_producer'
    responses = []
    for index in range(2):
        path = HERE / 'paired-firstdiv1' / ('request-%d.json' % index)
        if path.exists():
            r = json.loads(path.read_text())
            responses.append(dict(index=index, response=r['response'], payload_sha256=r['payload_sha256']))
    result = dict(coverage=[ac, zc], comparable_blocks=compared_blocks,
        comparable_fingerprint_rows=compared_rows, first_confirmed=first, classification=cause,
        difference_counts=dict(sorted(counts.items())), first_differences=earliest.rows,
        sampled_differences=sampled.rows, first_key_cache_differences=key_changes.rows,
        indexer_examples=indexers.rows, responses=responses, qualification=False,
        caveats=['Order is real prefill chunk then layer and known stage dependencies, not wall-clock stream order.',
                 'All-position hidden/residual, indexer rows and q_ready/mqa_out are fingerprinted; mix tensors and other stages are sampled.',
                 'API top-20 logprobs are not proof of identical full model logits.',
                 'Legacy topk_indices operation samples are excluded: they include unused shared buffers on layers without an indexer; only executed indexer selection rows count.',
                 'A full gathered-K difference requires causal score-window analysis before attributing a query difference.',
                 'Partial common-prefix evidence is partial, never complete two-request validation.'])
    target = HERE / 'analysis.json'
    target.write_text(json.dumps(result, indent=2))
    print(json.dumps(dict(output=str(target), coverage=result['coverage'], first_confirmed=first,
        classification=cause, difference_groups=len(counts), responses=len(responses)), indent=2))


if __name__ == '__main__':
    main()
