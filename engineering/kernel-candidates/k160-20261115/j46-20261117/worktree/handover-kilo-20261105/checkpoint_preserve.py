"""CPU-only checkpoint inventory; never imports torch or changes runtime/services."""
import datetime
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
REPO = Path('/opt/deepseek-v41/historical-projects/dsv4-fast-correct-dspark-20261104')
ROOT = HERE.parent / 'fast-correct-dspark-20261104'
RUN = ROOT / 'kernel-kerneltargetref28-T'

def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8*1024*1024), b''):
            h.update(block)
    return h.hexdigest()

def command(args):
    p = subprocess.run(args, cwd=REPO, text=True, capture_output=True, timeout=120)
    return {'command': args, 'returncode': p.returncode, 'stdout': p.stdout, 'stderr': p.stderr}

def save(name, value):
    (HERE / name).write_text(json.dumps(value, indent=2) + '\n')

def inventory():
    commands = [
        ['git','status','--short'], ['git','rev-parse','HEAD'],
        ['git','branch','--show-current'], ['git','remote','-v'],
        ['git','log','--oneline','-10'], ['git','diff','--','.gitignore'],
        ['git','ls-remote','gitea','refs/heads/research/codex-kv-canonical-tp-20261105','refs/heads/backup/dsv4-kv-canonical-20261105','refs/tags/dsv4-target-eager-correctness-ref28-20261105*'],
        ['systemctl','--user','status','dsv4-c2.service','--no-pager'],
        ['systemctl','--user','cat','dsv4-c2.service'],
        ['systemctl','--user','cat','dsv4-dspark-kerneltargetref28.service'],
        ['journalctl','--user','-u','dsv4-dspark-kerneltargetref28.service','--no-pager','-n','100'],
        ['curl','--fail','--max-time','10','-sS','-o','/dev/null','-w','%{http_code}','http://127.0.0.1:18320/health'],
        ['lslocks','--json','-o','PID,COMMAND,PATH'],
        ['findmnt','-t','nfs,nfs4'], ['uname','-a'], ['lscpu'],
        ['lspci','-nn'], ['shutdown','--show'],
    ]
    stamp = datetime.datetime.now(datetime.timezone.utc).isoformat()
    save('SYSTEM-GIT-inventory-' + sys.argv[1] + '.json', {'utc':stamp,'commands':[command(c) for c in commands]})
    kfd=[]
    for entry in Path('/sys/class/kfd/kfd/proc').iterdir():
        pid=entry.name
        try:
            kfd.append({'pid':int(pid), 'cmdline':Path('/proc',pid,'cmdline').read_bytes().replace(b'\0',b' ').decode(), 'cgroup':Path('/proc',pid,'cgroup').read_text()})
        except (FileNotFoundError, PermissionError):
            kfd.append({'pid':pid,'unreadable':True})
    save('GPU-OWNERS-' + sys.argv[1] + '.json', {'utc':stamp,'kfd':kfd})
    if sys.argv[1] != 'initial':
        return
    queue=json.loads((ROOT/'queue-boundary43-cold-kerneltargetref28.json').read_text())
    seals=queue['experiments'][0]['files']
    matches=[]; mismatches=[]; missing=[]
    for name, expected in seals.items():
        path=Path(name)
        if not path.is_file():
            missing.append(name); continue
        actual=digest(path)
        if actual==expected:
            matches.append(name)
        else:
            mismatches.append({'path':name,'expected':expected,'actual':actual})
    save('REF28-SOURCE-SEAL-VERIFICATION.json', {'utc':stamp,'sealed_count':len(seals),'matched_count':len(matches),'mismatches':mismatches,'missing':missing})
    report=json.loads((REPO/'local-evidence/kerneltargetref28-r0-stage-analysis-v1.json').read_text())
    layers=[x for x in report['by_stage'] if x['stage']=='layer_output']
    same=report['simultaneous_by_stage']
    save('REF28-VERIFIED-SUMMARY.json', {'scope':report['scope'],'analysis_rank':0,'by_layer':layers,'layer_count':len(layers),'c1c4_unequal':sum(x['matched']-x['equal'] for x in layers),'within_forward_unequal':sum(x['matched']-x['equal'] for x in same),'within_forward_comparisons':sum(x['matched'] for x in same),'gates':json.loads((RUN/'verdict.json').read_text()),'criteria':'analyze_target_stages.py:32 torch.equal on uint8 views; histories/position/token/prefix matched at lines 58-65. Rank 0 layer outputs only; do not infer all-rank/intermediate equality.'})
    extensions=json.loads((RUN/'runtime-identity.json').read_text())['extensions']
    save('RUNTIME-EXTENSION-VERIFICATION.json', [{'path':str(REPO/'runtime/vllm'/name),'ref28_sha256':expected,'current_sha256':digest(REPO/'runtime/vllm'/name),'match':digest(REPO/'runtime/vllm'/name)==expected} for name,expected in extensions.items()])
    save('PRESERVATION-INPUTS.json', {'utc':stamp,'untracked':subprocess.check_output(['git','ls-files','--others','--exclude-standard'],cwd=REPO,text=True).splitlines(),'tracked':subprocess.check_output(['git','ls-files'],cwd=REPO,text=True).splitlines()})
    print(json.dumps({'seal_matched':len(matches),'seal_mismatches':mismatches,'missing':missing,'layer_count':len(layers),'unequal':sum(x['matched']-x['equal'] for x in layers)},indent=2))

if __name__ == '__main__':
    inventory()
