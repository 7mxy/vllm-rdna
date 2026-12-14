"""CPU-only regressions, publication hashes, syntax and result consistency."""
import ast
import hashlib
import json
from pathlib import Path
import re
import sys
import unittest

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent


def main():
    result = unittest.TextTestRunner(verbosity=2).run(
        unittest.defaultTestLoader.discover(str(ROOT / 'tests'), pattern='test_public_csr.py'))
    assert result.wasSuccessful()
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
    assert report['validation_completed'] and report['original_boundary']['locally_validated']
    assert report['retrieval']['presence'] == [True, True]
    assert report['retrieval']['strict_exact'] == [False, False]
    assert report['runtime_seconds'] < report['runtime_budget_seconds'] == 2700
    assert report['c2_health'] == 200 and report['c2_ownership_verified']
    remaining = report['remaining_earliest_effective_divergence']
    assert (remaining['layer'], remaining['position'], remaining['rank']) == (8, 15658, 3)
    assert remaining['scores_identical'] and not remaining['membership_identical']
    assert not remaining['cutoff_tie_cause_proven'] and not report['production_promotion']
    cfg = json.loads((ROOT / 'configs/order-only-correction.json').read_text())['env_overrides']
    assert cfg['VLLM_DSV4_CANONICAL_PREFILL_INDICES'] == '1'
    assert all(value == '0' for key, value in cfg.items() if key != 'VLLM_DSV4_CANONICAL_PREFILL_INDICES')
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
    print(json.dumps(dict(public_cpu_tests=result.testsRun, manifest_files=len(manifest['files']),
        hashes_syntax_results_scope_checks=True, gpu_work_launched=False)))


if __name__ == '__main__':
    main()
