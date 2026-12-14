"""CPU-only checks: manifest hashes, syntax, JSON validity and result consistency."""
import ast
import hashlib
import json
from pathlib import Path
import re
import sys

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent


def main():
    manifest = json.loads((ROOT / 'MANIFEST.json').read_text())
    for entry in manifest['files']:
        path = ROOT / entry['published_path']
        assert path.resolve().is_relative_to(ROOT)
        assert path.stat().st_size == entry['published_bytes']
        assert hashlib.sha256(path.read_bytes()).hexdigest() == entry['published_sha256'], path
    for path in ROOT.rglob('*.py'):
        ast.parse(path.read_text())
    for path in ROOT.rglob('*.json'):
        json.loads(path.read_text())
    report = json.loads((ROOT / 'evidence/final-report.json').read_text())
    assert report['validation_completed'] and report['gpu_work']
    tie = report['cutoff_tie_determination']
    assert tie['status'] == 'PROVEN'
    assert tie['n_equal'] == 2 and tie['n_slots'] == 1 and tie['tied_columns'] == [343, 2640]
    assert tie['cutoff_bits'] == 'c001766e' and tie['r13_membership_hashes_reproduced']
    assert report['offline_determinism_check']['native_distinct_membership_hashes'] == 2
    assert report['offline_determinism_check']['repaired_distinct_membership_hashes'] == 1
    assert report['c2_health'] == 200 and report['c2_ownership_verified']
    assert report['runtime_seconds'] < report['runtime_budget_seconds'] == 2700
    assert not report['production_changed'] and not report['production_promotion']
    gpu = json.loads((ROOT / 'evidence/gpu-capture-analysis.json').read_text())
    assert gpu['score_row_bit_identical_all_ranks'] and len(gpu['score_row_sha256s']) == 1
    assert all(row['ambiguous'] and row['native_ok'] for row in gpu['per_rank'])
    for path in ROOT.rglob('*'):
        if not path.is_file():
            continue
        assert path.suffix in ('.py', '.json', '.md', '.patch'), path
        assert path.stat().st_size < 2_000_000, path
        text = path.read_text()
        assert not re.search(r'-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----|\bhf_[A-Za-z0-9]{25,}|\bghp_[A-Za-z0-9]{25,}', text), path
        private_markers = ('/' + 'home' + '/m/', '/' + 'mnt' + '/u2ssd/',
                           '/' + 'mnt' + '/bughunt-ssd/', '192' + '.168' + '.1.')
        assert not any(private in text for private in private_markers), path
    print(json.dumps(dict(manifest_files=len(manifest['files']),
        hashes_syntax_results_scope_checks=True, gpu_work_launched=True)))


if __name__ == '__main__':
    main()
