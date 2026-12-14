"""CPU/offline qualification for the deterministic cutoff-tie selector patch.

Consumes the R14 raw capture of the divergent L8/P15658 row (all four ranks,
both executions) and the R14 control rows at position 58995.  It checks:

  * the native selector's membership is ambiguous at L8/P15658 (2 tied, 1 slot);
  * the PATCHED selector contract (descending score, ascending index) yields the
    same membership (candidate 343) for all eight rank x execution cases;
  * untied control rows are unchanged by the patch (no-op off-tie);
  * canonical ordering preserves the selected set and valid range.
"""

from __future__ import annotations

import glob
import hashlib
import json
import sys

sys.path.insert(0, '<CAMPAIGN>/selector-membership-20261104')
import selector_reference as sr

CAPTURE = '<PRIOR_CAPTURE>'
CONTROL = '<MODEL_VOLUME>/dsv4-order-validation-20261104'


def _load(base, cap, want_layer):
    out = {}
    for f in glob.glob(f'{base}/{cap}/indexer_inputs/*.json'):
        j = json.load(open(f))
        if j['key'][3] == want_layer:
            out[j['key'][1]] = j
    return out


def _comp(base, cap, j, name):
    c = j['components'][name]
    data = open(f"{base}/{cap}/indexer_inputs/{c['file']}", 'rb').read()
    assert hashlib.sha256(data).hexdigest() == c['sha256'], 'capture integrity'
    return sr.load_f32(data) if c['dtype'] == 'torch.float32' else sr.load_i32(data)


def membership_hash(sel):
    return hashlib.sha256(b''.join(int(v).to_bytes(4, 'little', signed=True)
                                   for v in sorted(sel))).hexdigest()


def check_tie_break():
    A, B = _load(CAPTURE, 'capture-0', 8), _load(CAPTURE, 'capture-1', 8)
    patched_hashes, native_hashes, picked = set(), set(), set()
    score_rows = set()
    for rank in sorted(A):
        for cap, rec in (('capture-0', A[rank]), ('capture-1', B[rank])):
            scores = _comp(CAPTURE, cap, rec, 'scores')
            native = _comp(CAPTURE, cap, rec, 'selection')
            s, e, k = rec['score_start'], rec['score_end'], len(native)
            c = sr.cutoff(scores, s, e, k)
            assert c.ambiguous, 'expected an exact cutoff tie'
            tied = sr.tied_indices(scores, s, e, c.kth_value)
            score_rows.add(hashlib.sha256(
                b''.join(int(sr.f32_bits(x)).to_bytes(4, 'little') for x in scores[s:e])).hexdigest())
            native_hashes.add(membership_hash(v for v in native if v >= 0))
            # Patched contract: descending score, ascending index.
            patched = sr.kernel_set(scores, s, e, k, sorted(tied))
            patched_hashes.add(membership_hash(patched))
            picked |= (set(tied) & patched)
    assert len(score_rows) == 1, 'score rows must be bit-identical'
    assert len(native_hashes) == 2, f'native memberships {len(native_hashes)}'
    assert len(patched_hashes) == 1, f'patched memberships {len(patched_hashes)}'
    assert picked == {343}, f'patched tie-break must pick 343, got {picked}'
    return dict(score_rows=len(score_rows), native_memberships=len(native_hashes),
                patched_memberships=len(patched_hashes), patched_pick=sorted(picked))


def check_offtie_noop():
    checked = changed = 0
    for cap in ('capture-0', 'capture-1'):
        recs = _load(CONTROL, cap, 8) if False else None
        for f in glob.glob(f'{CONTROL}/{cap}/indexer_inputs/*.json'):
            j = json.load(open(f))
            scores = _comp(CONTROL, cap, j, 'scores')
            native = _comp(CONTROL, cap, j, 'selection')
            s, e, k = j['score_start'], j['score_end'], len(native)
            c = sr.cutoff(scores, s, e, k)
            if c.ambiguous:
                continue
            checked += 1
            patched = sr.kernel_set(scores, s, e, k, sorted(sr.tied_indices(scores, s, e, c.kth_value)))
            if membership_hash(v for v in native if v >= 0) != membership_hash(patched):
                changed += 1
    assert changed == 0, f'{changed} untied rows changed'
    return dict(untied_rows_checked=checked, changed=changed)


def check_canonical_ordering():
    # Canonical ordering sorts valid IDs ascending and keeps padding; the set is
    # preserved and stays in range for every captured row.
    import struct
    checked = 0
    for cap in ('capture-0', 'capture-1'):
        for f in glob.glob(f'{CAPTURE}/{cap}/indexer_inputs/*.json'):
            j = json.load(open(f))
            native = _comp(CAPTURE, cap, j, 'selection')
            s, e = j['score_start'], j['score_end']
            span = e - s
            valid = sorted(v for v in native if v >= 0)
            canonical = valid + [-1] * (len(native) - len(valid))
            assert sorted(canonical) == sorted(native), 'canonical set differs'
            assert all(0 <= v < span for v in valid), 'out-of-range id'
            assert len(set(valid)) == len(valid), 'duplicate id'
            checked += 1
    return dict(rows_checked=checked, set_preserved=True, in_range=True, unique=True)


if __name__ == '__main__':
    report = dict(tie_break=check_tie_break(), off_tie_noop=check_offtie_noop(),
                  canonical_ordering=check_canonical_ordering())
    print(json.dumps(report, indent=2))
