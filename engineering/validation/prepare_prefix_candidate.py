"""Stage one isolated prefix-cache flag candidate; never runs a model server."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess

BASE = Path('/opt/deepseek-v41/rebase-evidence/prod/serve_v41_prod_cand3.sh')
SEALED = Path('/opt/deepseek-v41/rebase-evidence/performance-implementation-20261129/P0-control-seal-20261129T1051/snapshots/opt/deepseek-v41/rebase-evidence/prod/serve_v41_prod_cand3.sh')


def render(source):
    lines = source.splitlines(keepends=True)
    index = [i for i, line in enumerate(lines) if line.startswith('export EXTRA_ARGS=')]
    if len(index) != 1:
        raise ValueError('Expected exactly one EXTRA_ARGS assignment')
    i = index[0]
    if not lines[i].endswith("'\n") or '--enable-prefix-caching' in source:
        raise ValueError('Unexpected launcher quoting or prefix flag already present')
    lines[i] = lines[i][:-2] + " --enable-prefix-caching'\n"
    guard = '''# Isolated staged candidate, NOT a production launcher.
if [[ ${DSV41_CANDIDATE_WINDOW:-} != P1-* ]]; then
  echo 'Refusing: requires an explicitly authorized guarded P1 window.' >&2
  exit 78
fi
for name in DECBAL FAST FAST_EXPERTS_INT8 FAST_DENSE_Q8 DSPARK_FT DRAFT_EP_REDUCE ENGRAM_NVME; do
  if [[ -n ${!name:-} ]]; then
    echo "Refusing unrelated inherited candidate setting: $name" >&2
    exit 78
  fi
done
'''
    lines.insert(1, guard)
    return ''.join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if BASE.read_bytes() != SEALED.read_bytes():
        raise RuntimeError('Production launcher changed since control seal; reconcile before staging')
    original = BASE.read_text()
    candidate = render(original)
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out/'logs').mkdir()
    target = args.out/'serve_prefix_candidate.sh'
    target.write_text(candidate)
    (args.out/'base-launcher.sh').write_text(original)
    syntax = subprocess.run(['bash', '-n', str(target)], capture_output=True, text=True)
    if syntax.returncode:
        raise RuntimeError(syntax.stderr)
    (args.out/'manifest.json').write_text(json.dumps(dict(phase='P1', run_id=args.out.name,
        created_utc=datetime.now(timezone.utc).isoformat(), status='staged_not_run',
        hypothesis='RDNA V4.1 full-SWA prefix-cache reuse can avoid repeated prompt computation without state drift.',
        control_checkpoint='P0-control-seal-20261129T1051', base_path=str(BASE),
        base_sha256=hashlib.sha256(original.encode()).hexdigest(),
        candidate_sha256=hashlib.sha256(candidate.encode()).hexdigest(),
        changed_lever='Append --enable-prefix-caching to candidate3 EXTRA_ARGS, after base launcher negative flag.',
        extra_changes='Fail-closed entry guard and rejection of unrelated inherited experimental flags.',
        production_changed=False, server_started=False,
        unresolved=['Reference repeatability at c2/c4', 'RDNA full-SWA/compressor reuse across cache hits',
                    'Partial block and eviction state', 'Dedicated production downtime authorization']), indent=2)+'\n')
    (args.out/'result.json').write_text(json.dumps(dict(status='staged_not_run',
        shell_syntax='pass', gpu_test='not_run', numerical_gate='not_run', performance_gate='not_run'), indent=2)+'\n')
    (args.out/'handoff.json').write_text(json.dumps(dict(phase='P1', objective_complete=False,
        active_run=None, next_action='Finish P0 control analysis and prepare matched cold/warm prefix numerical probe; do not execute this launcher without authorized guarded GPU ownership.'), indent=2)+'\n')
    (args.out/'rollback.md').write_text('''# P1 staged prefix candidate rollback

Production and its launcher are unchanged. To abandon this candidate, do not run
it; retain this directory as rejected/unqualified evidence. No service operation
is needed. `base-launcher.sh` and manifest hashes record the pre-change input.

If later run in an explicitly authorized experiment, stop only its owned unit/
cgroup and restore production through the verified window restoration procedure.
Confirm admitted requests drain, four production workers, HTTP200 and a smoke
completion before another experiment. Do not copy this flag into production,
overwrite shared launchers, clear another owner's shared memory or delete the
V4.1 drop-in to force a V4 rollback. Promotion/rollback permissions stay separate.

Entry environment DSV41_CANDIDATE_WINDOW=P1-... is only a guard, not authorization.
''')
    print(f'Staged {target}; shell syntax PASS; production untouched; GPU tests NOT RUN')


if __name__ == '__main__':
    main()
