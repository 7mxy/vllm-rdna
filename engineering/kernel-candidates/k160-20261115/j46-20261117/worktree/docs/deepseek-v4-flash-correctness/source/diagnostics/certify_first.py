"""Small independently targeted certificate for the first real selection flip."""
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def data(path, item):
    value = path.read_bytes()
    assert hashlib.sha256(value).hexdigest() == item['sha256']
    return value


def main():
    certificate = dict(layer=2, logical_position=2051, row=3, chunk_positions=[2048, 2559],
                       ranks=[], first_attention_differences=[])
    for rank in range(4):
        roots = [HERE / ('capture-%d' % i) for i in range(2)]
        steps = [4, 120]
        indexers = [json.loads((root / 'row_fingerprints' /
            ('r%d-s%d-l2-indexer-t0.json' % (rank, step))).read_text())
            for root, step in zip(roots, steps)]
        x, y = indexers
        assert x['positions'] == y['positions'] == list(range(2048, 2560))
        result = dict(rank=rank, k_identical=x['k_sha256'] == y['k_sha256'],
            k_scale_identical=x['k_scale_sha256'] == y['k_scale_sha256'])
        for name in ('q', 'weights', 'scores', 'membership', 'selection'):
            raw = [data(root / 'row_fingerprints' / h['arrays'][name]['file'], h['arrays'][name])
                   for root, h in zip(roots, indexers)]
            result[name + '_identical'] = raw[0][3 * 32:4 * 32] == raw[1][3 * 32:4 * 32]
        boundaries = [json.loads((root / 'allrows' / ('r%d-s%d-l2.json' % (rank, step))).read_text())
                      for root, step in zip(roots, steps)]
        for name in ('hidden', 'residual'):
            assert boundaries[0]['components'][name]['present'] == boundaries[1]['components'][name]['present']
            if not boundaries[0]['components'][name]['present']:
                result[name + '_both_absent'] = True
                result[name + '_entire_chunk_identical'] = True
                continue
            raw = [data(root / 'allrows' / h['components'][name]['digest_file'], h['components'][name])
                   for root, h in zip(roots, boundaries)]
            result[name + '_entire_chunk_identical'] = raw[0] == raw[1]
        for stage in ('q_ready', 'mqa_out'):
            hs = [json.loads((root / 'row_fingerprints' /
                ('r%d-s%d-l2-%s.json' % (rank, step, stage))).read_text())
                for root, step in zip(roots, steps)]
            raw = [data(root / 'row_fingerprints' / h['arrays'][stage]['file'], h['arrays'][stage])
                   for root, h in zip(roots, hs)]
            unequal = [row for row in range(512) if raw[0][row * 32:(row + 1) * 32] !=
                       raw[1][row * 32:(row + 1) * 32]]
            result[stage + '_entire_chunk_identical'] = not unequal
            if unequal:
                certificate['first_attention_differences'].append(dict(rank=rank, stage=stage,
                    layer=2, position=2048 + unequal[0], differing_rows_in_chunk=len(unequal)))
        assert all(result[name] for name in ('k_identical', 'k_scale_identical', 'q_identical',
            'weights_identical', 'scores_identical', 'membership_identical',
            'hidden_entire_chunk_identical', 'residual_entire_chunk_identical',
            'q_ready_entire_chunk_identical'))
        assert not result['selection_identical']
        certificate['ranks'].append(result)
    certificate['classification'] = 'identical selector inputs/scores/membership; different ordering'
    certificate['attention_causality_limit'] = 'Order flip precedes numerical attention differences; complete attention KV operand equality was not separately captured.'
    # Do not misrepresent an order-only normalization as a complete model fix:
    # examine any later changed membership while this layer's inputs still match.
    right = {}
    for path in (HERE / 'capture-1/row_fingerprints').glob('*-l2-indexer-*.json'):
        h = json.loads(path.read_text())
        right[(h['rank'], tuple(h['positions']))] = (path, h)
    later_membership = []
    for path in (HERE / 'capture-0/row_fingerprints').glob('*-l2-indexer-*.json'):
        x = json.loads(path.read_text())
        yp, y = right[(x['rank'], tuple(x['positions']))]
        if x['arrays']['membership']['sha256'] == y['arrays']['membership']['sha256']:
            continue
        arrays = {}
        for name in ('q', 'weights', 'scores', 'membership'):
            arrays[name] = (data(path.parent / x['arrays'][name]['file'], x['arrays'][name]),
                            data(yp.parent / y['arrays'][name]['file'], y['arrays'][name]))
        left, right_data = arrays['membership']
        for row, position in enumerate(x['positions']):
            if left[row * 32:(row + 1) * 32] == right_data[row * 32:(row + 1) * 32]:
                continue
            case = dict(rank=x['rank'], layer=2, position=position,
                k_identical=x['k_sha256'] == y['k_sha256'],
                k_scale_identical=x['k_scale_sha256'] == y['k_scale_sha256'])
            for name in ('q', 'weights', 'scores'):
                u, v = arrays[name]
                case[name + '_identical'] = u[row * 32:(row + 1) * 32] == v[row * 32:(row + 1) * 32]
            later_membership.append(case)
    certificate['later_layer2_membership_differences'] = sorted(later_membership,
        key=lambda item: (item['position'], item['rank']))
    (HERE / 'first-divergence-certificate.json').write_text(json.dumps(certificate, indent=2))
    print(json.dumps(certificate, indent=2))


if __name__ == '__main__':
    main()
