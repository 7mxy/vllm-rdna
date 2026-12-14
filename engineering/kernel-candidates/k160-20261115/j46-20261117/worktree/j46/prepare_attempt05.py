"""Preserve attempt04 and configure one explicitly authorised resource-policy retry."""
import hashlib
import json
from pathlib import Path
import shutil
import sys
from uuid import uuid4

HERE=Path(__file__).resolve().parent; ROOT=HERE.parents[1]; KP=ROOT.parent
sys.path.insert(0,str(KP/"release"))
import deploy_k160 as d
import ipc_safety

def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def save(path,value): path.write_text(json.dumps(value,indent=2))
def idle():
    assert d.verify_deployment()["lan_health"] and not d.foreign_gpu_processes()
    d.idle()
    for unit in ("j46-profile","j46-recover"):
        assert d.run(["systemctl","--user","show",unit,"-p","MainPID","--value"]).stdout.strip()=="0"

def archive():
    idle(); assert not (ROOT/"attempt05-setup.json").exists()
    state=json.loads((HERE/"attempt/state.json").read_text())
    assert state["j40_restored"] and not state["restoration_armed"]
    dest=ROOT/"attempt-04-records"; dest.mkdir()
    for path in ROOT.iterdir():
        if path.is_file() and path.suffix in (".json",".sha256",".md",".log",".service"):
            shutil.copyfile(path,dest/path.name)
    for name in ("window.py","fresh_process.py","runtime-command.json","test_diagnostics.py"):
        shutil.copyfile(HERE/name,dest/name)
    pins={str(p):sha(p) for p in (HERE/"runtime-site").rglob("*") if p.is_file() and "__pycache__" not in p.parts}
    (HERE/"attempt").rename(dest/"attempt")
    save(ROOT/"attempt05-setup.json",dict(status="ARCHIVED_NOT_CONFIGURED",archive=str(dest),attention_sha256=pins))
    print("ATTEMPT04_ARCHIVED_J40_HEALTHY")

def configure():
    idle(); setup=json.loads((ROOT/"attempt05-setup.json").read_text())
    assert setup["status"]=="ARCHIVED_NOT_CONFIGURED"
    for path,digest in setup["attention_sha256"].items(): assert sha(path)==digest
    tests=json.loads((ROOT/"resource-validation.json").read_text()); assert tests["passed"] and not tests["torch_imported"]
    for path,digest in tests["source_sha256"].items(): assert sha(path)==digest
    command=json.loads((HERE/"runtime-command.json").read_text())
    private,nonce=ipc_safety.create_private()
    command["env"].update({key:str(private) for key in ("TMPDIR","TMP","TEMP","VLLM_RPC_BASE_PATH")})
    command["env"].update(J46_IPC_NONCE=nonce,KP_A2A_KEY="j46-resource-05")
    save(HERE/"runtime-command.json",command)
    save(ROOT/"attempt05-ipc-preflight.json",ipc_safety.preflight(command))
    plan=json.loads((HERE/"measurement-plan.json").read_text())
    for values in plan["cache_salts"].values():
        values.update(warmup=uuid4().hex+uuid4().hex,measurement=uuid4().hex+uuid4().hex)
    save(HERE/"measurement-plan.json",plan)
    from request_case import audit_server
    save(ROOT/"attempt05-api-preflight.json",audit_server(d.LAN))
    save(ROOT/"MAINTENANCE-AUTHORISED.json",dict(authorised_by_user=True,scope="J46_DIAGNOSTIC_ONLY",
        user_instruction_reference="Explicit user2026-11-18T06:50:12Z: Correct File-Size Limit and Complete Profiling; one bounded window after actual-service CPU resource preflight; J40 interruption allowed; no further approval",
        window_start_utc="2026-11-18T06:50:12+00:00",window_end_utc="2026-11-18T09:30:00+00:00",
        attempts_authorised=1,attempt="resource-policy-05",maximum_profile_runtime_seconds=2100,
        maximum_cleanup_seconds=90,maximum_independent_recovery_seconds=1800))
    files=[Path(line.split(None,1)[1].strip()) for line in (ROOT/"J46-INSTRUMENTATION.sha256").read_text().splitlines()]
    files += [HERE/name for name in ("resource_preflight.py","bounded_log.py","test_resources.py","prepare_attempt05.py")]
    (ROOT/"J46-INSTRUMENTATION.sha256").write_text("".join(f"{sha(p)}  {p}\n" for p in sorted(set(files))))
    setup.update(status="CONFIGURED_NOT_STARTED",resource_tests=tests["tests"],ipc_directory=str(private),
        numerical_and_attention_unchanged=True,resource_policy="512MiB production-equivalent;16MiB rotated log chunks independent")
    save(ROOT/"attempt05-setup.json",setup)
    print(json.dumps(dict(status=setup["status"],ipc_directory=str(private),resource_tests=tests["tests"])))

if __name__=="__main__": {"archive":archive,"configure":configure}[sys.argv[1]]()
