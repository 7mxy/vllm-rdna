"""Fail-closed qualification reporting for a bounded arm.

Separates four independent states: the runner process exited, the experiment
executed, the qualification passed, and C2 was restored. A PASS requires the
runner's recorded experiment status to be 'passed' AND every required gate to
have an explicit True verdict AND each gate's evidence file to exist on disk AND
(when the runner assigned one) the arm's client result and per-gate receipts to
agree on the run id and revision. A zero runner exit code is never sufficient on
its own.
"""
import json
from pathlib import Path

import run_receipt as rr


def qualification_verdict(root, revision, required_gates=None):
    root = Path(root)
    arm = 'kernel-' + revision
    state_path = root / ('state-' + revision + '.json')
    if not state_path.is_file():
        return dict(passed=False, reason='runner state file missing', status=None)
    row = json.loads(state_path.read_text()).get('runs', {}).get(arm)
    if row is None:
        return dict(passed=False, reason='experiment not recorded by the runner', status=None)
    status = row.get('status')
    out = root / arm
    if required_gates is None:
        experiment = out / 'experiment.json'
        required_gates = (json.loads(experiment.read_text()).get('required_gates', [])
                          if experiment.is_file() else [])
    if status != 'passed':
        return dict(passed=False, reason='runner did not record a passed experiment',
                    status=status, error=row.get('error'))
    verdict_path = out / 'verdict.json'
    if not verdict_path.is_file():
        return dict(passed=False, reason='verdict.json missing', status=status)
    verdict = json.loads(verdict_path.read_text())
    if not required_gates:
        return dict(passed=False, reason='no required gates declared', status=status)
    failed = [gate for gate in required_gates if verdict.get(gate) is not True]
    if failed:
        return dict(passed=False, reason='required gate not explicitly passed',
                    status=status, gates=failed)
    absent = [gate for gate in required_gates if not (out / (gate + '-execution.json')).is_file()]
    if absent:
        return dict(passed=False, reason='gate evidence file missing', status=status, evidence=absent)
    # Stage J6: when the runner assigned a run identity, the arm's own client
    # result and gate receipts must agree with it. This is what turns a
    # ConnectionRefused-with-exit-0 into a failure instead of a pass.
    run_id = row.get('run_id')
    if run_id is not None:
        if verdict.get('_run_id') != run_id or verdict.get('_revision') != revision:
            return dict(passed=False, reason='arm verdict run identity mismatch', status=status)
        # The c1/c4 measurement arm carries its own result file; other arms
        # (e.g. prefill) rely on their gate receipts.
        client_result = ('stagej-graph-client.json' if 'stagej_graph' in required_gates
                         else None)
        checked = rr.validate_arm(out, revision, required_gates, run_id,
                                  client_result=client_result)
        if not checked['passed']:
            return dict(passed=False, reason=checked['reason'], status=status)
    return dict(passed=True, status=status, gates={gate: True for gate in required_gates})
