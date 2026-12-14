"""CPU-only forensic inventory of preserved native packets; never qualifies a model."""
import collections
import hashlib
import json
from pathlib import Path

import torch

from physical_kv import effective_bytes, logical_rows_from_mapping, unpack

ROOT = Path('/opt/deepseek-v41/archive/codex-bench/artifacts/dsv4-recovery-20261027/fast-correct-dspark-20261104')
HERE = Path(__file__).parent


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def delta(a, b):
    if a.shape != b.shape:
        return dict(equal=False, shapes=[list(a.shape), list(b.shape)])
    mask = a != b
    result = dict(equal=bool(torch.equal(a, b)), differing=int(mask.sum()))
    if mask.any():
        result['first_index'] = mask.nonzero()[0].tolist()
        if a.is_floating_point():
            result['max_abs'] = float((a.float() - b.float()).abs().max())
    return result


def compare(a, b):
    result = {}
    for field in ('positions', 'input_ids', 'token_to_request', 'swa_block_table',
                  'compressed_block_table', 'q', 'native_output', 'sink'):
        if field in a and field in b:
            result[field] = delta(a[field], b[field])
    for field in ('input_prefix_sha256', 'request_ids', 'scale', 'layer', 'rank', 'compress_ratio'):
        result[field] = dict(equal=a.get(field) == b.get(field))
    for name, table, ratio in (('swa', 'swa_block_table', 1),
                                ('compressed', 'compressed_block_table', a['compress_ratio'])):
        if name not in a or name not in b:
            continue
        x, y = a[name], b[name]
        part = {f: delta(x[f], y[f]) for f in ('slots', 'csr_indices', 'csr_indptr', 'data', 'scales')}
        try:
            la = logical_rows_from_mapping(x, a[table], a['token_to_request'], a['positions'], ratio)
            lb = logical_rows_from_mapping(y, b[table], b['token_to_request'], b['positions'], ratio)
            part['logical_selection_equal'] = la == lb
            queries = []
            ex, ey = effective_bytes(x), effective_bytes(y)
            ux, uy = unpack(x), unpack(y)
            for i, (lx, ly) in enumerate(zip(la, lb)):
                if lx != ly:
                    queries.append(dict(query=i, membership_or_order_diff=True))
                    continue
                sx, tx = x['csr_indptr'][i:i+2].tolist()
                sy, ty = y['csr_indptr'][i:i+2].tolist()
                ix, iy = x['csr_to_packet'][sx:tx], y['csr_to_packet'][sy:ty]
                d = delta(ex[ix], ey[iy])
                if not d['equal']:
                    changed = (ex[ix] != ey[iy]).any(dim=1)
                    logical = torch.tensor(lx)[changed].tolist()
                    queries.append(dict(query=i, position=int(a['positions'][i]),
                        input_id=int(a['input_ids'][i]), differing_logical_rows=logical,
                        current_row_diff=(int(a['positions'][i])+1)//ratio-1 in logical,
                        bytes=d, values=delta(ux[ix], uy[iy])))
            part['divergent_queries'] = queries
        except ValueError as exc:
            part['mapping_error'] = str(exc)
        result[name] = part
    return result


def main():
    torch.set_num_threads(4)
    names = ['kernel-kernelphyskv1-E', 'kernel-kernelphyskv1-G', 'kernel-draftgraph2']
    packets = {name: {p.name: p for p in (ROOT/name/'physical').glob('native-*.pt')} for name in names}
    report = dict(scope='Existing captures only; matching hash does not prove accepted history or causal origin',
                  packet_counts={k: len(v) for k, v in packets.items()}, comparisons={})
    for left, right in ((names[0], names[1]), (names[1], names[2])):
        detail = []
        counts = collections.Counter()
        for filename in sorted(packets[left].keys() | packets[right].keys()):
            if filename not in packets[left] or filename not in packets[right]:
                detail.append(dict(packet=filename, missing=True))
                continue
            pa, pb = packets[left][filename], packets[right][filename]
            a = torch.load(pa, map_location='cpu', weights_only=True)
            b = torch.load(pb, map_location='cpu', weights_only=True)
            d = compare(a, b)
            byte_equal = all(d[k]['data']['equal'] and d[k]['scales']['equal'] for k in ('swa', 'compressed') if k in d)
            counts['packets'] += 1
            counts['raw_cache_equal'] += byte_equal
            counts['prefix_equal'] += d['input_prefix_sha256']['equal']
            counts['q_equal'] += d['q']['equal']
            counts['output_equal'] += d['native_output']['equal']
            if not byte_equal or not d['q']['equal'] or not d['native_output']['equal']:
                detail.append(dict(packet=filename, sha256=[sha(pa),sha(pb)], comparison=d))
        summary = []
        for item in detail:
            d = item['comparison']
            row = dict(packet=item['packet'], q_equal=d['q']['equal'], output=d['native_output'])
            for name in ('swa', 'compressed'):
                if name in d:
                    part = d[name]
                    queries = part.get('divergent_queries', [])
                    row[name] = dict(data=part['data']['differing'], scales=part['scales']['differing'],
                        logical_equal=part.get('logical_selection_equal'), error=part.get('mapping_error'),
                        divergent_queries=len(queries),
                        earliest_logical=min((min(q['differing_logical_rows']) for q in queries if q.get('differing_logical_rows')), default=None),
                        max_value_diff=max((q.get('values', {}).get('max_abs', 0) for q in queries), default=0))
            summary.append(row)
        report['comparisons'][left+'__'+right] = dict(counts=dict(counts), divergent_packets=detail)
        print(left+' vs '+right)
        print(json.dumps(summary, separators=(',', ':')))
    target = HERE/'local-evidence'/'physical-kv-forensics-v2.json'
    with target.open('x') as f:
        json.dump(report, f, indent=2)
    print(json.dumps({k:v['counts'] for k,v in report['comparisons'].items()}, indent=2))
    print(str(target))


if __name__ == '__main__':
    main()
