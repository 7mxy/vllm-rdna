"""Final CPU regression and evidence consistency gate (no model construction)."""
import json
import re
import ast
from pathlib import Path
import unittest
import autoregressive_scorer as scorer
from controlled_replay import digest, load_capture, SAMPLES, prefix


def main():
    # Other sessions may place unrelated artifacts in this shared directory.
    # Validate/hash only the scripts owned by this investigation.
    sources = [Path(name) for name in (
        'autoregressive_scorer.py','anchor_selection.py','controlled_replay.py',
        'check_live_authority.py','correction_controls.py','head_cpu_control.py',
        'gpu_projection_repro.py','methodology_eval.py','simulate_p00.py',
        'summarize_results.py','summarize_simulation.py',
        'test_autoregressive_scorer.py','test_replay_tools.py','validate_final.py')]
    for path in sources:
        ast.parse(path.read_text(),filename=str(path))
    suite = unittest.defaultTestLoader.loadTestsFromNames(['test_autoregressive_scorer','test_replay_tools'])
    tests = unittest.TextTestRunner(verbosity=2).run(suite)
    if not tests.wasSuccessful():
        raise AssertionError('regression tests failed')
    matched = json.loads(Path('matched-live-replay.json').read_text())
    assert len(matched['replays']) == 6
    for name,row in zip(SAMPLES,matched['replays']):
        sample,target,meta = load_capture(name)
        assert Path(row['path']).name == name
        assert row['native_accepted_prefix'] == prefix(row['native_proposals'],target)
        assert row['reference']['accepted_prefix'] == prefix(row['reference']['proposals'],target)
        assert row['teacher']['accepted_prefix'] == row['reference']['accepted_prefix']
    correction = json.loads(Path('correction-controls.json').read_text())
    assert len(correction) == 6
    for row in correction:
        assert row['full_ids'] == row['incremental_ids'] == row['reverse_sparse_ids']
    projection = json.loads(Path('head-cpu-control.json').read_text())
    for name,row in zip(SAMPLES,projection):
        sample,_,_ = load_capture(name)
        assert row['bf16_output_rounded_tokens'] == sample['proposals'][0].tolist()
    base = json.loads(Path('p00-anchor-policies.json').read_text())
    assert len(base['correctness']) == 395
    sim = json.loads(Path('p00-greedy-simulation.json').read_text())
    ids,_,_,prompt = scorer.load_sample(sim['sample'])
    ids = ids.tolist()
    assert digest(sim['sample']) == sim['sample_sha256'] == base['sample_sha256']
    for modes in sim['depths'].values():
        assert modes['original_offline_stride2']['anchors'] == list(range(14,409,2))
        assert modes['all_395_common_anchors']['anchors'] == list(range(14,409))
        for policy in ('simulated_live_ignore_eos','simulated_live_honor_eos'):
            result = modes[policy]
            expected = ids[prompt:prompt+result['max_new_tokens']]
            if not result['ignore_eos']:
                first = next((i for i,t in enumerate(expected) if t in result['eos_token_ids']),None)
                if first is not None:
                    expected = expected[:first+1]
            assert result['emitted_token_ids'] == expected
            assert result['accepted_draft_tokens'] + result['target_tokens'] == len(expected)
            assert len(result['visited_anchors']) == len(result['iterations']) == result['iteration_count']
            assert sum(x['emitted_tokens'] for x in result['iterations'])+result['prefill_emitted'] == len(expected)
    report = Path('DFLY2-ACCEPTANCE-FIDELITY.md').read_text()
    for depth in ('1','3','5'):
        match = re.search(r'<!-- visited-depth'+depth+r' -->\s*```json\s*(\[.*?\])\s*```',report,re.S)
        assert match is not None
        assert json.loads(match.group(1)) == sim['depths'][depth]['simulated_live_ignore_eos']['visited_anchors']
    assert ids[prompt] == 1  # consequential EOS boundary documented explicitly
    files = ['autoregressive_scorer.py','controlled_replay.py','anchor_selection.py',
        'methodology_eval.py','simulate_p00.py','short-anchor-14.json',
        'matched-live-replay.json','correction-controls.json','head-cpu-control.json',
        'live-authority.json','p00-anchor-policies.json','p00-greedy-simulation.json',
        'DFLY2-ACCEPTANCE-FIDELITY.md']
    receipt = dict(status='PASS',regression_tests=tests.testsRun,matched_captures=6,
        common_anchors=395,depths=[1,3,5],simulation_cases=6,
        syntax_checked_python_files=len(sources),
        sha256={path:digest(path) for path in sorted(set(files+[str(p) for p in sources]))})
    Path('final-validation.json').write_text(json.dumps(receipt,indent=2))
    print(json.dumps(receipt,indent=2))
    scorer.assert_no_kfd()


if __name__ == '__main__':
    main()
