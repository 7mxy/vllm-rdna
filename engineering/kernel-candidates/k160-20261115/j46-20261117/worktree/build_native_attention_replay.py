"""Seal one bounded native-only frozen-operand replay; never stop C2 or run GPUs."""
import hashlib
import json
from pathlib import Path
import sys

from prepare_recovery_guard import derive, EXPECTED_TEMPLATE_SHA
from shutdown_window import current_guarded_wrapper, require_current_window
from native_attention_replay import audit_operands,fp64_reference

HERE=Path(__file__).resolve().parent
ROOT=Path('/opt/deepseek-v41/archive/codex-bench/artifacts/dsv4-recovery-20261027')
HANDOFF=ROOT/'fast-correct-dspark-20261104'
PYTHON='/opt/deepseek-v41/venv/bin/python'
sys.path.insert(0,str(ROOT))
from fingerprint import collect,sha


def main():
    revision=sys.argv[1]
    if not revision.isalnum() or not revision.startswith('kernelnativeattn'):
        raise ValueError('Use unique alphanumeric kernelnativeattn revision')
    budget,unit_seconds=300,900
    require_current_window(budget,unit_seconds=unit_seconds)
    previous=json.loads((HANDOFF/'queue-boundary43-cold-kerneltargetstage13.json').read_text())['experiments'][0]
    env={key:value for key,value in previous['env'].items() if not key.startswith('DSV4_')}
    env['PYTHONPATH']=str(HERE)+':'+str(HERE/'runtime')
    source=HANDOFF/'kernel-kerneltargetstage13-T'/'physical'
    env['DSV4_NATIVE_REPLAY_SOURCE']=str(source)
    if '--partition-falsifier' in sys.argv[2:]:
        env['DSV4_NATIVE_PARTITION_FALSIFIER']='1'
    first,concurrent,left,right,key,comparison=audit_operands(source)
    reference=fp64_reference(first,left)
    audit_path=HANDOFF/(revision+'-operand-audit.json')
    with audit_path.open('x') as stream:
        json.dump(dict(logical_identity=list(key),comparison=comparison,
            q_shape=list(first['q'].shape),q_dtype=str(first['q'].dtype),
            saved_c1_max_abs_vs_fp64=float((first['native_output'][left].double()-reference).abs().max()),
            saved_c4_max_abs_vs_fp64=float((concurrent['native_output'][right].double()-reference).abs().max()),
            scope='CPU operand audit before GPU admission, no layout or native-kernel correctness verdict'),stream,indent=2)
    files=collect(HERE/'runtime')
    files[str(audit_path)]=sha(audit_path)
    for relative in ('native_attention_replay.py','physical_kv.py','compare_target_reference.py',
                     'inspect_physkv_provenance.py','shutdown_window.py','canonical_native_attention.py'):
        files[str(HERE/relative)]=sha(HERE/relative)
    for name in ('native-r3-L8-StageC1-0.pt','native-r3-L8-StageC4-2.pt'):
        files[str(source/name)]=sha(source/name)
    for path in (ROOT/'runner.py',ROOT/'fingerprint.py',
                 ROOT.parent/'dsv4-perf-20261023'/'run_guard.py'):
        files[str(path)]=sha(path)
    experiment=dict(id='kernel-'+revision+'-R',command=[PYTHON,'-B',str(HERE/'native_attention_replay.py')],
        cwd=str(HERE),env=env,files=files,source_seals=[],timeout_seconds=120,gpu=True,model_boot=False,
        required_gates=['replay_completed','frozen_operands_preserved'],
        qualification_scope='Native-only short L8 frozen operands; no model/graph/full correctness/performance qualification')
    if env.get('DSV4_NATIVE_PARTITION_FALSIFIER')=='1':
        experiment['required_gates'].append('partition_regression_pass')
    queue=HANDOFF/('queue-boundary43-cold-'+revision+'.json')
    with queue.open('x') as stream:
        json.dump(dict(budget_seconds=budget,max_boots=1,state_file='state-'+revision+'.json',
            short_cache_root='/tmp/d4tr1',experiments=[experiment]),stream,indent=2)
    original=(HANDOFF/'wrapper-long.py').read_bytes()
    assert hashlib.sha256(original).hexdigest()==EXPECTED_TEMPLATE_SHA
    wrapper=HANDOFF/('wrapper-'+revision+'.py')
    with wrapper.open('x') as stream:
        stream.write(current_guarded_wrapper(derive(original.decode(),budget),budget,unit_seconds))
    print(json.dumps(dict(revision=revision,queue_sha256=sha(queue),RuntimeMaxSec=unit_seconds,
        TimeoutStopSec=240,ExecStopPost=str(HANDOFF/'restore_c2.sh'),model_boot=False)))


if __name__=='__main__':
    main()
