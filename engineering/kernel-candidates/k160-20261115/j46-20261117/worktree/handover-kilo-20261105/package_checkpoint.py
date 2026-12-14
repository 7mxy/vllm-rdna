"""Explicit CPU-only source/evidence checkpoint, hash verification and backup.

No service or GPU operations. Existing evidence is read-only. No deletion.
"""
import datetime
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tarfile

from checkpoint_preserve import HERE, REPO, ROOT, RUN, digest, save

BACKUP=Path('/opt/deepseek-v41/cold-storage/archive/u2ssd-dsv4-recovery-20261105/ref28-checkpoint')
MODEL=Path('/opt/deepseek-v41/model-storage/models/DeepSeek-V4-Flash-0731-REAP-K160')
QUAL=Path('/opt/deepseek-v41/historical-projects/dsv4-firstdiv-control-fix/dsv4-qual-20261103')

def stamp():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()

def source_inputs():
    inputs=json.loads((HERE/'PRESERVATION-INPUTS.json').read_text())
    queue=json.loads((ROOT/'queue-boundary43-cold-kerneltargetref28.json').read_text())
    files={Path(p) for p in queue['experiments'][0]['files']}
    files.update(REPO/p for p in inputs['tracked']+inputs['untracked'])
    files.update([REPO/'.gitignore',REPO/'source-origin.json',REPO/'preparation.json'])
    files.update(p for p in QUAL.iterdir() if p.is_file())
    files.update(p for p in MODEL.iterdir() if p.name in {'config.json','tokenizer.json','tokenizer_config.json','generation_config.json','model.safetensors.index.json','special_tokens_map.json'})
    files.update([Path('/opt/deepseek-v41/host/.config/systemd/user/dsv4-c2.service'),Path('/opt/deepseek-v41/build-history/rocm10/phase-c2/serve_c2.sh')])
    files.update(Path('/opt/deepseek-v41/build-history/rocm10/src/vllm-rdna-v031-rocm101/vllm').glob('*.so'))
    # mHC and environment package versions are dependencies, not a model reload.
    files.add(Path('/opt/deepseek-v41/archive/codex-bench/artifacts/dsv4-perf-20261023/mhc_fixed_partition.py'))
    return sorted(p for p in files if p.is_file())

def metadata():
    paths=source_inputs()
    fixture=json.loads((QUAL/'TOPK-MODEL-FIXTURES.json').read_text())
    items=[]
    for row in fixture['items']:
        item={k:v for k,v in row.items() if k!='prompt'}
        item['prompt_content_sha256']=hashlib.sha256(row['prompt'].encode()).hexdigest()
        item['expected_answer']=row['key']
        item['answer_character_positions']=[m.start() for m in re.finditer(re.escape(row['key']),row['prompt'])]
        items.append(item)
    selected={}
    for name in ['torch','vllm','triton','transformers','safetensors','numpy','psutil']:
        try: selected[name]=importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError: selected[name]=None
    queue=json.loads((ROOT/'queue-boundary43-cold-kerneltargetref28.json').read_text())
    save('REPRODUCIBILITY.json',{
        'utc':stamp(),'research_passing_commit':'a2b3d88de3f0c91b07c571f782b251e25747afc8',
        'runtime_revision':'No runtime .git directory; exact queue content seals are the revision.',
        'runtime_origin':str(json.loads((REPO/'source-origin.json').read_text())['source']),
        'python':sys.executable,'package_versions':selected,
        'protected_production_extension_hashes':{str(p):digest(p) for p in Path('/opt/deepseek-v41/build-history/rocm10/src/vllm-rdna-v031-rocm101/vllm').glob('*.so')},
        'model_path':str(MODEL),'model_config':json.loads((MODEL/'config.json').read_text()),
        'weight_content_hash_status':'Not computed here; metadata/index hashes do not identify all weight bytes.',
        'queue_environment':queue['experiments'][0]['env'],
        'boot_spec':json.loads((ROOT/'kernel-kerneltargetref28-T-boot.json').read_text()),
        'diagnostic_sampling':{'temperature':0,'ignore_eos':True,'max_tokens':'exact fixture token_ids length','seed':'No explicit request seed. Do not invent one; preserve config default and forced fixture IDs.'},
        'long_fixture_path':str(QUAL/'TOPK-MODEL-FIXTURES.json'),'long_fixture_sha256':digest(QUAL/'TOPK-MODEL-FIXTURES.json'),
        'long_fixture_items':items,'long_fixture_other_fields':{k:v for k,v in fixture.items() if k!='items'},
        'long_sampling':{'temperature':0,'max_tokens':64,'stream':True,'seed':'No explicit request seed in qual_client.one; any new seed schedule must be explicit and matched, not claimed original.'},
        'source_manifest_count':len(paths),'source_files':{str(p):digest(p) for p in paths},
    })
    # Preserve the original checkpoint before replacing the current-state index.
    old=HERE/'CHECKPOINT-before-preservation-20261105.json'
    if not old.exists(): shutil.copy2(HERE/'CHECKPOINT.json',old)
    save('CHECKPOINT.json',{
        'schema_version':2,'utc':stamp(),'task':'checkpoint, preservation and handover only; no GPU work',
        'checkout':str(REPO),'branch':'research/codex-kv-canonical-tp-20261105',
        'passing_commit':'a2b3d88de3f0c91b07c571f782b251e25747afc8',
        'milestone_tag':'dsv4-target-eager-correctness-ref28-20261105',
        'remote':'http://gitea.invalid/project-owner/V620-DeepSeek-Kernel-Lab.git',
        'backup_branch_preserved':'backup/dsv4-kv-canonical-20261105 at c754780ed44d2bfd1715578dcac0bae658487f22; do not move',
        'runtime_revision':'7819/7819 queue content seals matched; see REF28-SOURCE-SEAL-VERIFICATION.json',
        'experiment_id':'kernel-kerneltargetref28-T','artifact_path':str(RUN),
        'source_seal_queue':str(ROOT/'queue-boundary43-cold-kerneltargetref28.json'),
        'completed_gates':json.loads((RUN/'verdict.json').read_text()),
        'post_run_analysis':json.loads((HERE/'REF28-VERIFIED-SUMMARY.json').read_text()),
        'qualification_scope':'Short forced-token target-only eager diagnostic; rank0 captured layer outputs, not universal correctness.',
        'primary_mission':'Fastest practical numerically reliable long-context-capable server with reproducible deployment; ref28 is not completion',
        'latest_user_scope_utc':'2026-11-05T12:34:26Z',
        'unresolved_objectives':['Phase1 matched corrected eager c1/c4 performance and overhead attribution','Phase2 repeated original 58996-token natural retrieval c1/c4','Phase3 lower-overhead deterministic MoE/MLA, graph and DSpark qualification','Final fully qualified fast reproducible deployment'],
        'production':{'scope':'systemctl --user','service':'dsv4-c2.service','health':'http://127.0.0.1:18320/health','lock':'/tmp/dsv4-v620-performance.lock','initial_health_http':200,'initial_owner_pid':1610785,'changes_made':False,'final_verification':'See SYSTEM-GIT-inventory-final.json and GPU-OWNERS-final.json'},
        'independent_audit':'Exactly one CPU-only qwen-review; see QWEN-INDEPENDENT-AUDIT.md and disposition',
        'backup':{'destination':str(BACKUP),'verification':'See PRESERVATION-RECEIPT.json; do not assume until receipt says verified'},
        'evidence_manifest':'EVIDENCE-MANIFEST.sha256','source_inventory':'REPRODUCIBILITY.json',
        'standalone_prompt':str(HERE/'NEW-CODEX-WINDOW-PROMPT.md'),
        'rollback':'No runtime/service change in this window. Restore only to separate scratch checkout, verify manifests; never reset baseline or move milestone.',
        'stop_condition':'This window stops after preservation, audit and prompt. Latest user authorizes bounded guarded experiments and isolated HIP development in the NEW window only.',
    })
    print('Metadata and checkpoint written; source paths',len(paths))

def review_and_mirror():
    inputs=json.loads((HERE/'PRESERVATION-INPUTS.json').read_text())
    findings=[]
    for name in inputs['untracked']:
        path=REPO/name
        if path.suffix not in {'.py','.md','.json'} or path.stat().st_size > 2*1024*1024:
            findings.append({'path':name,'reason':'unexpected type/size'})
            continue
        data=path.read_text()
        if re.search(r'-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----|gh[pousr]_[A-Za-z0-9]{30,}|AKIA[A-Z0-9]{16}|glpat-[A-Za-z0-9_-]{20,}',data):
            findings.append({'path':name,'reason':'credential signature'})
    save('RESEARCH-FILE-REVIEW.json',{'utc':stamp(),'reviewed_paths':inputs['untracked'],'findings':findings,'scope':'Explicit initial untracked .py/.md/.json allowlist; signature scan is not an absolute guarantee of secret absence; no logs, weights, runtime binaries or credentials staged.'})
    assert not findings,findings
    target=REPO/'handover-kilo-20261105'
    target.mkdir(exist_ok=True)
    # Small human/machine handover records in Git; primary tensors remain external.
    for p in HERE.iterdir():
        if p.is_file() and p.suffix in {'.md','.json','.py'} and p.name!='PRESERVATION-RECEIPT.json':
            shutil.copy2(p,target/p.name)
    fix=target/'runtime-fix-backup'
    fix.mkdir(exist_ok=True)
    for p in (HERE/'runtime-fix-backup').iterdir():
        if p.is_file(): shutil.copy2(p,fix/p.name)
    print('Explicit research allowlist reviewed and handover mirrored for Git')

def manifest():
    files=set(source_inputs())
    # Preserve original raw evidence for P1/P2 and the prior generating-frontier chain.
    for p in ROOT.rglob('*'):
        if p.is_file() and not p.is_symlink() and ('kerneltarget' in str(p.relative_to(ROOT)) or 'kernelmxfp4' in str(p.relative_to(ROOT))):
            files.add(p)
    files.update(p for p in (REPO/'local-evidence').glob('*.json') if p.is_file())
    files.update(p for p in HERE.rglob('*') if p.is_file() and p.name not in {'EVIDENCE-MANIFEST.sha256','PRESERVATION-RECEIPT.json'} and '__pycache__' not in p.parts)
    (HERE/'EVIDENCE-MANIFEST.sha256').write_text(''.join(digest(p)+'  '+str(p)+'\n' for p in sorted(files)))
    print('Manifest files',len(files),'bytes',sum(p.stat().st_size for p in files))

def snapshot():
    assert BACKUP.parent.is_dir()
    assert subprocess.check_output(['findmnt','-n','-t','nfs,nfs4','-o','SOURCE','--target',str(BACKUP.parent)],text=True).strip()=='192.0.2.1:/mnt/STOR/coldstorage'
    BACKUP.mkdir(exist_ok=True)
    paths=sorted(set(source_inputs()) | {p for p in HERE.rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.name != 'PRESERVATION-RECEIPT.json'})
    archive=BACKUP/'source-checkpoint-ref28.tar'
    assert not archive.exists(), 'Do not overwrite checkpoint archive'
    with tarfile.open(archive,'w',dereference=True) as tar:
        for p in paths:
            assert '.git' not in p.parts and p.suffix not in {'.safetensors','.key','.pem'} and p.name not in {'.env','credentials','credentials.json'}
            tar.add(p,arcname=str(p).lstrip('/'),recursive=False)
    # Verify EVERY stored member against the source, not just tar table readability.
    with tarfile.open(archive,'r') as tar:
        verified=0
        for member in tar:
            if member.isfile():
                h=hashlib.sha256()
                f=tar.extractfile(member)
                for block in iter(lambda:f.read(8*1024*1024),b''): h.update(block)
                assert h.hexdigest()==digest(Path('/')/member.name),member.name
                verified+=1
    save('SOURCE-ARCHIVE-VERIFICATION.json',{'utc':stamp(),'archive':str(archive),'sha256':digest(archive),'members_content_verified':verified,'excluded':['Git internal metadata (separate bundle)','model weights','credentials/private keys','.env','unrelated files','logs from source archive (raw experiment logs separately in evidence)'],'model_weights_backed_up':False})
    print('Source archive fully verified',verified)

def backup():
    assert BACKUP.is_dir()
    entries=[]
    # Additive rsync to the established NFS TrueNAS destination; never --delete.
    # Manifest is the allowlist; original paths are mirrored under payload/.
    payload=BACKUP/'payload'
    payload.mkdir(exist_ok=True)
    lines=(HERE/'EVIDENCE-MANIFEST.sha256').read_text().splitlines()
    allowlist=b'\0'.join(line.split('  ',1)[1].lstrip('/').encode() for line in lines)+b'\0'
    subprocess.run(['rsync','-aL','--relative','--from0','--files-from=-','/','%s/'%payload],input=allowlist,check=True,timeout=600)
    for line in lines:
        expected,name=line.split('  ',1)
        source=Path(name); target=payload/name.lstrip('/')
        assert digest(target)==expected,name
        entries.append((expected,name))
    shutil.copy2(HERE/'EVIDENCE-MANIFEST.sha256',BACKUP/'EVIDENCE-MANIFEST.sha256')
    print('Backup evidence files read-back hash verified',len(entries))
    return entries

def verify_receipt():
    entries=backup()
    bundle=BACKUP/'V620-DeepSeek-Kernel-Lab-ref28-allrefs.bundle'
    verify=subprocess.run(['git','bundle','verify',str(bundle)],cwd=REPO,text=True,capture_output=True,check=True)
    heads=subprocess.check_output(['git','bundle','list-heads',str(bundle)],cwd=REPO,text=True)
    # An actual scratch clone demonstrates reconstruction independent of live .git.
    restore=BACKUP/'restore-readability.git'
    if not restore.exists(): subprocess.run(['git','clone','--bare',str(bundle),str(restore)],check=True,timeout=180)
    restored=subprocess.check_output(['git','--git-dir='+str(restore),'rev-parse','refs/tags/dsv4-target-eager-correctness-ref28-20261105^{}'],text=True).strip()
    assert restored=='a2b3d88de3f0c91b07c571f782b251e25747afc8'
    receipt={'utc':stamp(),'status':'VERIFIED','destination':str(BACKUP),'evidence_files_sha256_readback_verified':len(entries),'manifest_sha256':digest(HERE/'EVIDENCE-MANIFEST.sha256'),'bundle':str(bundle),'bundle_sha256':digest(bundle),'bundle_verify':verify.stdout+verify.stderr,'bundle_heads':heads,'scratch_bare_restore':str(restore),'restored_tag_commit':restored,'source_archive':json.loads((HERE/'SOURCE-ARCHIVE-VERIFICATION.json').read_text()),'limitations':['Not an entire OS/ROCm environment or full model-weight backup','NFS readback hashes verified, not a physical TrueNAS disk-loss drill','Original full archives and existing TrueNAS copies unchanged; this is an additive ref28 checkpoint'],'production_final_inventory':'SYSTEM-GIT-inventory-final.json and GPU-OWNERS-final.json'}
    save('PRESERVATION-RECEIPT.json',receipt)
    shutil.copy2(HERE/'PRESERVATION-RECEIPT.json',BACKUP/'PRESERVATION-RECEIPT.json')
    assert digest(HERE/'PRESERVATION-RECEIPT.json')==digest(BACKUP/'PRESERVATION-RECEIPT.json')
    print('Preservation receipt verified',len(entries))

def archive_evidence():
    """One contiguous transfer avoids tens of thousands of NFS metadata writes."""
    assert BACKUP.is_dir()
    entries=[line.split('  ',1) for line in (HERE/'EVIDENCE-MANIFEST.sha256').read_text().splitlines()]
    archive=BACKUP/'essential-evidence-ref28-final.tar'
    assert not archive.exists(), 'Never overwrite a previous archive attempt'
    with tarfile.open(archive,'w',dereference=True) as tar:
        for expected,name in entries:
            assert digest(name)==expected, 'Source changed after sealing: '+name
            tar.add(name,arcname=name.lstrip('/'),recursive=False)
    expected_by_name={name.lstrip('/'):expected for expected,name in entries}
    seen=set()
    prompt_name=str(HERE/'NEW-CODEX-WINDOW-PROMPT.md').lstrip('/')
    prompt=bytearray()
    with tarfile.open(archive,'r|') as tar:
        for member in tar:
            assert member.isfile(),member.name
            h=hashlib.sha256()
            f=tar.extractfile(member)
            for block in iter(lambda:f.read(8*1024*1024),b''):
                h.update(block)
                if member.name==prompt_name:prompt.extend(block)
            assert h.hexdigest()==expected_by_name[member.name],member.name
            seen.add(member.name)
    assert seen==set(expected_by_name)
    # Also extract the standalone prompt to scratch and compare, without any runtime imports.
    restored_prompt=BACKUP/'RESTORED-NEW-CODEX-WINDOW-PROMPT.md'
    restored_prompt.write_bytes(prompt)
    assert digest(restored_prompt)==digest(HERE/'NEW-CODEX-WINDOW-PROMPT.md')
    shutil.copy2(HERE/'EVIDENCE-MANIFEST.sha256',BACKUP/'EVIDENCE-MANIFEST.sha256')
    bundle=BACKUP/'V620-DeepSeek-Kernel-Lab-ref28-final-allrefs.bundle'
    result=subprocess.run(['git','bundle','verify',str(bundle)],cwd=REPO,text=True,capture_output=True,check=True)
    restore=BACKUP/'restore-final-readability.git'
    assert not restore.exists()
    subprocess.run(['git','clone','--bare',str(bundle),str(restore)],check=True,timeout=120)
    tag=subprocess.check_output(['git','--git-dir='+str(restore),'rev-parse','refs/tags/dsv4-target-eager-correctness-ref28-20261105^{}'],text=True).strip()
    head=subprocess.check_output(['git','--git-dir='+str(restore),'rev-parse','refs/heads/research/codex-kv-canonical-tp-20261105'],text=True).strip()
    current=subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip()
    assert tag=='a2b3d88de3f0c91b07c571f782b251e25747afc8' and head==current
    receipt={'utc':stamp(),'status':'VERIFIED','destination':str(BACKUP),'verified_evidence_representation':'essential-evidence-ref28-final.tar; loose payload is PARTIAL and NOT the verified restore source',
        'prior_attempts':[{'method':'loose-file additive rsync','attempt':1,'timeout_seconds':600,'status':'TIMEOUT; partial files retained'},{'method':'loose-file additive rsync','attempt':2,'timeout_seconds':600,'status':'TIMEOUT; partial files retained'}],
        'evidence_archive':str(archive),'evidence_archive_sha256':digest(archive),'evidence_members_sha256_readback_verified':len(seen),'manifest_sha256':digest(HERE/'EVIDENCE-MANIFEST.sha256'),
        'restored_prompt_sha256':digest(restored_prompt),'bundle':str(bundle),'bundle_sha256':digest(bundle),'bundle_verify':result.stdout+result.stderr,'restored_tag_commit':tag,'restored_research_head':head,
        'source_archive':json.loads((HERE/'SOURCE-ARCHIVE-VERIFICATION.json').read_text()),
        'limitations':['Not a full OS/ROCm/model-weight backup','Source archive is the earlier verified checkpoint snapshot; final handover updates are in the final bundle and evidence archive','Loose payload from two bounded failed attempts remains incomplete; restore from verified archives instead','NFS read-back checks, not a physical NAS disaster drill'],'production_final_inventory':'See SYSTEM-GIT-inventory-final.json and GPU-OWNERS-final.json'}
    save('PRESERVATION-RECEIPT.json',receipt)
    shutil.copy2(HERE/'PRESERVATION-RECEIPT.json',BACKUP/'PRESERVATION-RECEIPT.json')
    assert digest(HERE/'PRESERVATION-RECEIPT.json')==digest(BACKUP/'PRESERVATION-RECEIPT.json')
    print('VERIFIED evidence archive members',len(seen),'research HEAD',head,flush=True)

if __name__=='__main__':
    {'metadata':metadata,'review':review_and_mirror,'manifest':manifest,'snapshot':snapshot,'backup':backup,'receipt':verify_receipt,'archive':archive_evidence}[sys.argv[1]]()
