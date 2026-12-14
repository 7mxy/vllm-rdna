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
    assert report['arm_A_ordering']['status'].startswith('PASS')
    assert report['arm_B_membership']['status'].startswith('PASS')
    assert report['arm_B_membership']['l8_p15658_membership_distinct_hashes'] == 1
    assert report['arm_B_membership']['score_identical_membership_divergent_rows_layers_2_and_8'] == 0
    cpu = report['cpu_qualification']
    assert cpu['tie_break']['patched_memberships'] == 1 and cpu['tie_break']['patched_pick'] == [343]
    assert cpu['off_tie_noop']['changed'] == 0
    assert report['retrieval']['recovered'] == [True, True]
    assert report['c2_health'] == 200 and report['c2_ownership_verified']
    assert not report['production_changed'] and not report['production_promotion']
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
