"""Archive retry02 and configure the one user-authorised wrapper-repair attempt."""
import hashlib
import json
from pathlib import Path
import shutil
import sys

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
KP=ROOT.parent
sys.path.insert(0,str(KP / "release"))
import deploy_k160 as d
import ipc_safety


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def save(path,value): path.write_text(json.dumps(value,indent=2))


def healthy_idle():
    assert d.verify_deployment()["lan_health"] and not d.foreign_gpu_processes()
    d.idle()
    for name in ("j46-profile.service","j46-recover.service"):
        assert d.run(["systemctl","--user","show",name,"-p","MainPID","--value"]).stdout.strip()=="0"


def archive():
    healthy_idle()
    assert not (ROOT / "attempt03-setup.json").exists()
    state=json.loads((HERE / "attempt/state.json").read_text())
    assert state["j40_restored"] and not state["restoration_armed"]
    dest=ROOT / "attempt-02-records"
    dest.mkdir()
    for path in ROOT.iterdir():
        if path.is_file() and path.suffix in (".json",".sha256",".md",".log"):
            shutil.copyfile(path,dest/path.name)
    for name in ("runtime-command.json","window.py","launch_runtime.py"):
        shutil.copyfile(HERE/name,dest/name)
    observer=HERE / "runtime-site/j46_diagnostics/observer.py"
    shutil.copyfile(observer,dest/"observer.py")
    prior=json.loads((ROOT / "retry-setup.json").read_text())["unchanged_attention_source_sha256"]
    assert sha(observer)==prior[str(observer)]
    (HERE / "attempt").rename(dest/"attempt")
    save(ROOT / "attempt03-setup.json",dict(status="ARCHIVED_NOT_CONFIGURED",prior_archive=str(dest),
         prior_attention_source_sha256=prior,prior_observer_sha256=sha(dest/"observer.py")))
    print("ATTEMPT02_ARCHIVED_J40_HEALTHY")


def configure():
    healthy_idle()
    setup=json.loads((ROOT / "attempt03-setup.json").read_text())
    assert setup["status"]=="ARCHIVED_NOT_CONFIGURED"
    tests=json.loads((ROOT / "wrapper-validation.json").read_text())
    assert tests["passed"] and not tests["torch_imported"]
    for path,digest in tests["source_sha256"].items(): assert sha(path)==digest
    observer=HERE / "runtime-site/j46_diagnostics/observer.py"
    for path,digest in setup["prior_attention_source_sha256"].items():
        if path != str(observer): assert sha(path)==digest
    command=json.loads((HERE / "runtime-command.json").read_text())
    private,nonce=ipc_safety.create_private()
    command["env"].update({key:str(private) for key in ("TMPDIR","TMP","TEMP","VLLM_RPC_BASE_PATH")})
    command["env"].update(J46_IPC_NONCE=nonce,KP_A2A_KEY="j46-authorised-wrapper-repair-03")
    save(HERE / "runtime-command.json",command)
    proof=ipc_safety.preflight(command)
    save(ROOT / "attempt03-ipc-preflight.json",proof)
    save(ROOT / "MAINTENANCE-AUTHORISED.json",dict(authorised_by_user=True,scope="J46_DIAGNOSTIC_ONLY",
        user_instruction_reference="Explicit user2026-11-17T19:28:08Z: J46 — Repair Diagnostic Wrapper and Complete Profiling; one additional bounded attempt after regression tests; no further approval; preserve canonical guard/numerical runtime; stop if startup fails again",
        window_start_utc="2026-11-17T19:28:08+00:00",window_end_utc="2026-11-17T21:30:00+00:00",
        attempts_authorised=1,attempt="wrapper-repair-03",maximum_profile_runtime_seconds=2100,
        maximum_cleanup_seconds=90,maximum_independent_recovery_seconds=1800))
    old=[Path(line.split(None,1)[1].strip()) for line in (ROOT / "J46-INSTRUMENTATION.sha256").read_text().splitlines()]
    files=sorted(set(old+[HERE / "test_wrapper.py",HERE / "prepare_attempt03.py"]))
    (ROOT / "J46-INSTRUMENTATION.sha256").write_text("".join(f"{sha(path)}  {path}\n" for path in files))
    setup.update(status="CONFIGURED_NOT_STARTED",new_observer_sha256=sha(observer),
        ipc_preflight=proof,wrapper_tests=tests["tests"],numerical_files_changed=False,
        scope="Diagnostic wrapper metadata repair only; optional _o_proj sub-timer may be removed by existing StageJ single-link installer, while outer attention/stage timers remain")
    save(ROOT / "attempt03-setup.json",setup)
    print(json.dumps(dict(status=setup["status"],ipc_directory=str(private),max_socket_bytes=proof["max_actual_path_bytes"],wrapper_tests=tests["tests"])))


if __name__=="__main__":
    {"archive":archive,"configure":configure}[sys.argv[1]]()
