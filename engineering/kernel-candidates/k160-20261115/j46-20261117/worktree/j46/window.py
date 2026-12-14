"""PREPARED ONLY. Explicit future authorisation required before any stop/GPU work."""
import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import threading
import socket

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
KP = ROOT.parent
ATTEMPT = HERE / "attempt"
sys.path.insert(0, str(KP / "release"))
sys.path.insert(0, str(KP))
import deploy_k160 as d
import driver_vram
import ipc_safety


def atomic(path, value):
    temp = path.with_suffix(".tmp")
    with temp.open("w") as stream:
        json.dump(value, stream, indent=2)
        stream.flush()
        os.fsync(stream.fileno())
    temp.replace(path)
    fd = os.open(path.parent, os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def authorise(path, now=None):
    if not path.is_file():
        raise PermissionError("No explicit maintenance authorisation; production will not be interrupted")
    value = json.loads(path.read_text())
    now = now or datetime.datetime.now(datetime.timezone.utc)
    start = datetime.datetime.fromisoformat(value["window_start_utc"])
    end = datetime.datetime.fromisoformat(value["window_end_utc"])
    if (value.get("authorised_by_user") is not True or value.get("scope") != "J46_DIAGNOSTIC_ONLY" or
        not value.get("user_instruction_reference") or start.tzinfo is None or end.tzinfo is None or
        not start <= now < end or (end-now).total_seconds() < 5190):
        raise PermissionError("Authorisation must cover55min bounded forward work +90s cleanup +30min independent recovery")
    return value


def verify_pins():
    preservation = json.loads((HERE / "preservation.json").read_text())
    if d.sha(KP / "release/MANIFEST.sha256") != preservation["source_j40_manifest_sha256"]:
        raise RuntimeError("J40 release manifest changed")
    if d.sha("/opt/deepseek-v41/kernels/prod-j36-register/MANIFEST.sha256") != preservation["sealed_j36_manifest_sha256"]:
        raise RuntimeError("Sealed J36 manifest changed")
    d.run(["sha256sum", "-c", str(KP / "release/MANIFEST.sha256")])
    d.run(["sha256sum", "-c", "/opt/deepseek-v41/kernels/prod-j36-register/MANIFEST.sha256"])
    for path, digest in preservation["source_dropins"].items():
        if d.sha(path) != digest:
            raise RuntimeError("J40 drop-in changed: "+path)
    if {str(p) for p in d.DROPIN_LIVE.parent.glob("*.conf")} != set(preservation["source_dropins"]):
        raise RuntimeError("Unexpected production drop-in set")
    return preservation


def current_j40():
    if d.service_state().get("ActiveState") != "active" or not d.health(d.LOCAL) or not d.health(d.LAN):
        return False
    info = d.verify_deployment()
    execstart = d.run(["systemctl","--user","show","dsv4-c2","-p","ExecStart"]).stdout
    return (info["lan_health"] and info["model"] == "dsv4-flash" and info["max_model_len"] == 204800 and
            str(KP / "release/serve_c2_k160_dense2d.sh") in execstart)


def require_supervision():
    states = {}
    for name in ("j46-profile.service","j46-recover.service"):
        text = d.run(["systemctl","--user","show",name,"-p","LoadState","-p","FragmentPath",
                      "-p","DropInPaths","-p","MainPID","-p","ActiveState"]).stdout
        row = dict(line.split("=",1) for line in text.splitlines() if "=" in line)
        if row.get("LoadState") != "loaded" or row.get("DropInPaths") or d.sha(row["FragmentPath"]) != d.sha(ROOT / name):
            raise RuntimeError("Pinned supervisor/recovery units required without overrides")
        states[name] = row
    main = states["j46-profile.service"]
    if int(main.get("MainPID","0")) != os.getpid() or main.get("ActiveState") != "active":
        raise RuntimeError("Refusing unsupervised/foreign controller invocation")
    return states


def recover():
    path = ATTEMPT / "state.json"
    if not path.exists():
        print("NO_ARMED_WINDOW_NO_ACTION")
        return
    state = json.loads(path.read_text())
    if not state.get("restoration_armed"):
        print("NO_ARMED_WINDOW_NO_ACTION")
        return
    verify_pins()
    if not current_j40():
        # systemd KillMode=control-group completes before ExecStopPost. Never
        # kill arbitrary clients or start beside a surviving experimental owner.
        deadline = time.monotonic()+90
        while d.foreign_gpu_processes() and time.monotonic() < deadline:
            time.sleep(0.5)
        if d.foreign_gpu_processes():
            raise RuntimeError("Foreign/surviving GPU owner: recovery refuses competing model")
        before = d.service_state()
        if before.get("ActiveState") == "activating":
            deadline = time.monotonic()+1500
            while time.monotonic() < deadline and not current_j40():
                time.sleep(2)
        else:
            previous = before.get("InvocationID")
            d.run(["systemctl","--user","reset-failed","dsv4-c2"])
            action = "restart" if before.get("ActiveState") == "active" else "start"
            d.run(["systemctl","--user",action,"--no-block","dsv4-c2"])
            d.wait_new_service(previous, seconds=1500)
        if not current_j40():
            raise RuntimeError("J40 restoration verification failed")
    state.update(restoration_armed=False, j40_restored=True)
    atomic(path, state)
    try:
        ipc_cleanup = ipc_safety.cleanup(json.loads((HERE / "runtime-command.json").read_text())["env"])
    except Exception as exc:
        ipc_cleanup = dict(removed=False,error=repr(exc))  # Never mask successful J40 recovery.
    atomic(ATTEMPT / "recovery.json", dict(j40_health_http=200, verification=d.verify_deployment(),
        rollback_readiness=d.verify_rollback_readiness(), verified_utc=time.time(),ipc_cleanup=ipc_cleanup))
    print("J40_RESTORED_VERIFIED")


def wait_runtime(server, seconds=600):
    deadline = time.monotonic()+seconds
    while time.monotonic() < deadline:
        status = server.poll()
        if status is not None:
            raise RuntimeError(f"Diagnostic runtime exited during startup, status={status}; see server.log")
        if d.health("http://127.0.0.1:18321"):
            return True
        time.sleep(2)
    raise RuntimeError("Isolated diagnostic runtime readiness timeout")


def run(auth_path):
    # Absolute ordering requirement: no stop, GPU, mkdir-attempt or lock until
    # explicit new user authorisation and all read-only checks have passed.
    window_started=time.monotonic()
    auth = authorise(auth_path)
    command = json.loads((HERE / "runtime-command.json").read_text())
    ipc_proof = ipc_safety.preflight(command)  # Must fail BEFORE any stop/armed state.
    atomic(ROOT / "retry-ipc-preflight-before-stop.json",ipc_proof)
    from request_case import audit_server
    from fresh_process import validate_plan
    plan=json.loads((HERE / "measurement-plan.json").read_text())
    validate_plan(plan)
    plan['_deadline_monotonic']=window_started+3300
    atomic(ROOT / "harness-preflight-before-stop.json",audit_server(d.LAN))
    if command["env"].get("VLLM_SERVER_DEV_MODE","0")!="0" or "--api-key" in command["argv"]:
        raise RuntimeError("Unexpected development API/auth configuration")
    with socket.socket(socket.AF_INET,socket.SOCK_STREAM) as probe:
        probe.bind(("127.0.0.1",18321))
    verify_pins()
    supervision = require_supervision()
    if not current_j40() or d.foreign_gpu_processes():
        raise RuntimeError("Healthy exclusive J40 required")
    d.idle()
    if ATTEMPT.exists():
        raise RuntimeError("One fresh attempt only; do not overwrite evidence")
    for row in json.loads((HERE / "runtime-source-manifest.json").read_text()):
        if d.sha(row["copy"]) != row["sha256"]:
            raise RuntimeError("Isolated runtime differs from numerical reference")
    d.run(["sha256sum", "-c", str(ROOT / "J46-INSTRUMENTATION.sha256")])
    from resource_preflight import preflight as resource_preflight
    atomic(ROOT / "resource-preflight-before-stop.json",resource_preflight(command,d,ROOT))
    ATTEMPT.mkdir()
    (ATTEMPT / "evidence").mkdir()
    atomic(ATTEMPT / "authorization.json", auth)
    state = dict(restoration_armed=True, maintenance_authorised=True, started=time.time(),
                  production_before=d.service_state(), supervision=supervision,deadline_monotonic=plan['_deadline_monotonic'])
    atomic(ATTEMPT / "state.json", state)  # Armed BEFORE stop, fsync + replace.
    d.run(["systemctl","--user","stop","dsv4-c2"], timeout=180)
    lock = open("/tmp/dsv4-v620-performance.lock", "a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    server, sampler = None, None
    try:
        if list(Path("/sys/class/kfd/kfd/proc").iterdir()):
            raise RuntimeError("Unexpected GPU owner after stop")
        from fresh_process import run as run_fresh_cells
        run_fresh_cells(plan,command,ATTEMPT,d,atomic,wait_runtime,driver_vram)
    except BaseException as exc:
        atomic(ATTEMPT / "failure.json", dict(error_type=type(exc).__name__, error=repr(exc), utc=time.time()))
        raise
    finally:
        if sampler is not None:
            try:
                sampler.stop()
            except Exception as exc:
                atomic(ATTEMPT / "sampler-failure.json",dict(error=repr(exc)))
        if server is not None:
            server.terminate()
            try:
                server.wait(timeout=60)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait(timeout=30)
        lock.close()
        # Independent ExecStopPost runs AFTER systemd cleans the remaining child
        # process cgroup, including workers, even if this controller was killed.


if __name__ == "__main__":
    if sys.argv[1:] == ["recover"]:
        recover()
    elif len(sys.argv) == 3 and sys.argv[1] == "run":
        run(Path(sys.argv[2]))
    else:
        raise SystemExit("Usage: window.py run <explicit-authorisation.json> | recover")
