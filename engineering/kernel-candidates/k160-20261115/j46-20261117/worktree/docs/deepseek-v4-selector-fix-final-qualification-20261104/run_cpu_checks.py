"""CPU-only checks: JSON validity, result consistency and scope hygiene."""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main():
    report = json.loads((ROOT / 'evidence/final-report.json').read_text())
    assert report['validation_completed'] and report['gpu_work']
    assert report['candidate_commit'] == '0bd26597e07ca0422c23ea67237b225189eced3d'
    gates = report['gates']
    assert gates['build_and_binary_identity']['result'] == 'PASS'
    assert gates['canonical_ordering']['result'] == 'PASS'
    assert gates['MERIDIAN_retrieval']['result'] == 'PASS'
    assert gates['ORCHARD_retrieval']['result'] == 'PASS'
    assert gates['full_greedy_reproducibility']['result'].startswith('FAIL')
    assert gates['perplexity']['result'] == 'NOT TESTED'
    assert gates['c2_restoration']['result'] == 'PASS'
    assert report['decision'] == 'CONDITIONAL GO'
    assert not report['production_changed'] and not report['production_promotion']

    ret = json.loads((ROOT / 'evidence/retrieval-and-determinism.json').read_text())
    assert ret['cand']['recovered'] == 6 and ret['base']['recovered'] == 5
    assert ret['cand']['all_outputs_deterministic'] is False
    assert ret['cand']['determinism']['MERIDIAN-48271']['distinct_sequences'] == 2
    assert ret['base']['determinism']['MERIDIAN-48271']['distinct_sequences'] == 3
    assert all(t == 58996 for t in ret['cand']['prompt_tokens'])

    conc = json.loads((ROOT / 'evidence/concurrency.json').read_text())
    assert conc['cand']['all_recovered'] is False and conc['base']['all_recovered'] is False
    assert sum(r['recovered'] for r in conc['cand']['results']) == 3
    assert sum(r['recovered'] for r in conc['base']['results']) == 2

    for path in ROOT.rglob('*'):
        if not path.is_file():
            continue
        assert path.suffix in ('.py', '.json', '.md'), path
        text = path.read_text()
        private = ('/' + 'home' + '/m/', '/' + 'mnt' + '/u2ssd/',
                   '/' + 'mnt' + '/bughunt-ssd/', '192' + '.168' + '.1.')
        assert not any(marker in text for marker in private), path
        assert not re.search(r'-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----', text), path
    print(json.dumps(dict(checks=True, decision=report['decision'])))


if __name__ == '__main__':
    main()
