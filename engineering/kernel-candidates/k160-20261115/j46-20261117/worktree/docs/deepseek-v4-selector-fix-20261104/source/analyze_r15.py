"""Analyse the R15 paired capture: does the deterministic selector fix work?

Arm B (membership): at L8/P15658 the patched selector must return the same
membership for every rank and both executions, and it must be candidate 343.

Arm A (ordering): at L2/P2051 the canonical consumption fix must keep the
selected membership identical while the native traversal order varies.

The earliest remaining divergence is computed from the per-row membership and
selection digests of all captured indexer chunks.
"""

from __future__ import annotations

import glob
import hashlib
import json
import os
import sys

sys.path.insert(0, '<CAMPAIGN>/selector-membership-20261104')
import selector_reference as sr

CAP = '<CAPTURE>'
TARGET = dict(layer=8, position=15658)
ORDERING = dict(layer=2, position=2051)


def _recs(layer):
    out = {}
    for cap in ('capture-0', 'capture-1'):
        for f in glob.glob(f'{CAP}/{cap}/indexer_inputs/*.json'):
            j = json.load(open(f))
            if j['key'][3] == layer:
                out[(cap, j['key'][1])] = j
    return out


def _comp(cap, j, name):
    c = j['components'][name]
    data = open(f"{CAP}/{cap}/indexer_inputs/{c['file']}", 'rb').read()
    assert hashlib.sha256(data).hexdigest() == c['sha256']
    return sr.load_f32(data) if c['dtype'] == 'torch.float32' else sr.load_i32(data)


def mh(sel):
    return hashlib.sha256(b''.join(int(v).to_bytes(4, 'little', signed=True)
                                   for v in sorted(sel))).hexdigest()


def analyse_layer(spec):
    recs = _recs(spec['layer'])
    rows = []
    for (cap, rank), j in sorted(recs.items()):
        if j['key'][4] != spec['position']:
            continue
        scores = _comp(cap, j, 'scores')
        native = _comp(cap, j, 'selection')
        s, e, k = j['score_start'], j['score_end'], len(native)
        c = sr.cutoff(scores, s, e, k)
        tied = sr.tied_indices(scores, s, e, c.kth_value)
        sel = [v for v in native if v >= 0]
        rows.append(dict(capture=cap, rank=rank, pool=e - s, topk=k,
                         n_above=c.n_above, n_equal=c.n_equal, n_slots=c.n_slots,
                         ambiguous=c.ambiguous, tied=tied,
                         membership_sha256=mh(sel),
                         picked=sorted(set(tied) & set(sel)),
                         native_ok=sr.validate_native_selection(native, s, e, k)['ok']))
    hashes = {r['membership_sha256'] for r in rows}
    return dict(target=spec, cases=len(rows), distinct_memberships=len(hashes),
                memberships=sorted(hashes), rows=rows)


def earliest_remaining():
    def collect(cap):
        out = {}
        for f in glob.glob(f'{CAP}/{cap}/row_fingerprints/*-indexer-*.json'):
            j = json.load(open(f))
            pos = j['positions']
            out[(j['layer'], j['rank'], pos[0], pos[-1])] = j
        return out

    def dig(cap, j, name):
        d = open(f"{CAP}/{cap}/row_fingerprints/{j['arrays'][name]['file']}", 'rb').read()
        return [d[i:i + 32] for i in range(0, len(d), 32)]

    A, B = collect('capture-0'), collect('capture-1')
    common = sorted(set(A) & set(B))
    earliest = None
    count = 0
    for key in common:
        layer, rank, pos0, _ = key
        sa, sb = dig('capture-0', A[key], 'scores'), dig('capture-1', B[key], 'scores')
        ma, mb = dig('capture-0', A[key], 'membership'), dig('capture-1', B[key], 'membership')
        score_diff = [i for i in range(len(sa)) if sa[i] != sb[i]]
        memb_diff = [i for i in range(len(ma)) if ma[i] != mb[i]]
        if not score_diff and memb_diff:
            for i in memb_diff:
                count += 1
                if earliest is None or (pos0 + i, layer, rank) < earliest:
                    earliest = (pos0 + i, layer, rank)
    return dict(chunks_compared=len(common),
                score_identical_membership_divergent_rows=count,
                earliest=dict(position=earliest[0], layer=earliest[1], rank=earliest[2]) if earliest else None)


if __name__ == '__main__':
    report = dict(
        membership_arm=analyse_layer(TARGET),
        ordering_arm=analyse_layer(ORDERING),
        earliest_remaining=earliest_remaining(),
    )
    json.dump(report, open(os.path.join(os.path.dirname(__file__), 'r15-analysis.json'), 'w'), indent=2)
    m = report['membership_arm']
    print(json.dumps(dict(membership_cases=m['cases'],
                          membership_distinct=m['distinct_memberships'],
                          membership_hashes=m['memberships'],
                          membership_picks=[r['picked'] for r in m['rows']],
                          ordering_distinct=report['ordering_arm']['distinct_memberships'],
                          earliest=report['earliest_remaining']), indent=2))
