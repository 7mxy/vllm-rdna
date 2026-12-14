"""Preserve the valid32K reference and configure bounded forward recovery."""
import hashlib,json,shutil,sys
from pathlib import Path
from uuid import uuid4
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];KP=ROOT.parent
sys.path.insert(0,str(KP/"release"))
import deploy_k160 as d
import ipc_safety
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,v):p.write_text(json.dumps(v,indent=2))
def idle():
    assert d.verify_deployment()["lan_health"] and not d.foreign_gpu_processes();d.idle()
    for unit in ("j46-profile","j46-recover"):
        assert d.run(["systemctl","--user","show",unit,"-p","MainPID","--value"]).stdout.strip()=="0"
def archive():
    idle();assert not(ROOT/"forward06-setup.json").exists()
    out=HERE/"attempt";state=json.loads((out/"state.json").read_text())
    assert state["j40_restored"] and not state["restoration_armed"]
    dest=ROOT/"attempt-05-records";dest.mkdir()
    for p in ROOT.iterdir():
        if p.is_file() and p.suffix in (".json",".sha256",".md",".log",".service"):shutil.copyfile(p,dest/p.name)
    for name in ("window.py","fresh_process.py","request_case.py","measurement-plan.json","runtime-command.json"):
        shutil.copyfile(HERE/name,dest/name)
    shutil.copytree(HERE/"runtime-site",dest/"runtime-site",ignore=shutil.ignore_patterns("__pycache__"))
    out.rename(dest/"attempt")
    reference=json.loads((dest/"attempt/requests.json").read_text())["prefill32k"]["reference"]
    assert reference["cache_proof"]["cold_prefix_verified"]
    source=dest/"attempt/cells/prefill32k-reference"
    reuse=dict(reference=reference,warmup=json.loads((source/"warmup.json").read_text()),
        activation=json.loads((source/"worker-activation.json").read_text()),source=str(source),
        source_measurement_sha256=sha(source/"measurement.json"),
        numerical_command=json.loads((source/"runtime-command.json").read_text()),
        caveat="Reference from prior maintenance window; exact numerical configuration/cache proof retained, wall-time overhead comparison is cross-window")
    save(ROOT/"reused-reference32.json",reuse)
    save(ROOT/"forward06-setup.json",dict(status="ARCHIVED_NOT_CONFIGURED",archive=str(dest),
        protected_attention_nonadmission={str(p):sha(p) for p in (HERE/"runtime-site").rglob("*") if p.is_file() and "__pycache__" not in p.parts and p.name!="observer.py"}))
    print("ATTEMPT05_ARCHIVED_VALID32K_REFERENCE_PRESERVED")
def configure():
    idle();setup=json.loads((ROOT/"forward06-setup.json").read_text());assert setup["status"]=="ARCHIVED_NOT_CONFIGURED"
    tests=json.loads((ROOT/"forward-validation.json").read_text());assert tests["passed"]
    for path,digest in tests["source_sha256"].items():assert sha(path)==digest
    for path,digest in setup["protected_attention_nonadmission"].items():assert sha(path)==digest
    cmd=json.loads((HERE/"runtime-command.json").read_text());private,nonce=ipc_safety.create_private()
    cmd["env"].update({key:str(private) for key in ("TMPDIR","TMP","TEMP","VLLM_RPC_BASE_PATH")})
    cmd["env"].update(J46_IPC_NONCE=nonce,KP_A2A_KEY="j46-forward-06")
    save(HERE/"runtime-command.json",cmd);save(ROOT/"forward06-ipc-preflight.json",ipc_safety.preflight(cmd))
    plan=json.loads((HERE/"measurement-plan.json").read_text())
    reused=json.loads((ROOT/'reused-reference32.json').read_text())
    assert plan['cache_salts']['prefill32k']['warmup']==reused['warmup']['cache_salt']
    assert plan['cache_salts']['prefill32k']['measurement']==reused['reference']['cache_salt']
    plan.update(reuse_reference32=str(ROOT/"reused-reference32.json"),forward_recovery=True,
        main_budget_seconds=3300,correction_wait_seconds=300,max_corrective_retries_per_class=2)
    save(HERE/"measurement-plan.json",plan)
    save(ROOT/"MAINTENANCE-AUTHORISED.json",dict(authorised_by_user=True,scope="J46_DIAGNOSTIC_ONLY",
        user_instruction_reference="Explicit user2026-11-18T07:48:24Z bounded forward-fixing; preserve valid reference; at most two corrective retries per class; unsafe failure restores J40; no J47 or numerical changes",
        window_start_utc="2026-11-18T07:48:24+00:00",window_end_utc="2026-11-18T11:00:00+00:00",attempt="forward-06"))
    files=[Path(line.split(None,1)[1].strip()) for line in (ROOT/"J46-INSTRUMENTATION.sha256").read_text().splitlines()]
    files += [HERE/name for name in ("forward_recovery.py","test_forward.py","prepare_forward06.py","runtime-site/j46_diagnostics/memory_admission.py")]
    (ROOT/"J46-INSTRUMENTATION.sha256").write_text("".join(f"{sha(p)}  {p}\n" for p in sorted(set(files))))
    setup.update(status="CONFIGURED_NOT_STARTED",private_ipc=str(private),tests=tests["tests"],
        deadline="55min main +90s owned cleanup +30min independent restore <=86.5min overall",reused_reference=True)
    save(ROOT/"forward06-setup.json",setup);print(json.dumps(setup))
if __name__=="__main__":{"archive":archive,"configure":configure}[sys.argv[1]]()
