"""Qualified additive cutover with an independently callable, owned-overlay rollback."""
import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time
import urllib.request
import uuid

import psutil

ROOT = Path(__file__).resolve().parent
PACKAGE = ROOT.parent / "prod-j36-register"
STATE = ROOT / "REGISTER-DEPLOYMENT-STATE.json"
EVENTS = ROOT / "REGISTER-DEPLOYMENT-EVENTS.jsonl"
try:
    META = json.loads((PACKAGE/"RELEASE.json").read_text())
except (OSError,ValueError):
    if sys.argv[1:] not in (["--recover"],["--rollback"]):
        raise
    # Rollback must not depend on the new package remaining readable.
    META = dict(overlay="/opt/deepseek-v41/host/.config/systemd/user/dsv4-c2.service.d/j36-register.conf",
                launcher="/opt/deepseek-v41/build-history/rocm10/phase-c2/serve_c2_j36_register.sh")
OVERLAY = Path(META["overlay"])
BASE = "http://127.0.0.1:18320"
LAN = "http://gitea.invalid"


def read_state():
    return json.loads(STATE.read_text()) if STATE.exists() else {}


def mark(phase, **values):
    state = read_state()
    state.update(values, phase=phase, utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
    replacement = STATE.with_name(STATE.name+".new")
    replacement.write_text(json.dumps(state,indent=2))
    os.replace(replacement,STATE)
    with EVENTS.open("a") as stream:
        stream.write(json.dumps(state)+"\n")
    print("REGISTER_DEPLOY "+phase,flush=True)


def command(*args, timeout=60):
    return subprocess.run(args,check=True,timeout=timeout,capture_output=True,text=True).stdout


def fetch(path, lan=False):
    with urllib.request.urlopen((LAN if lan else BASE)+path,timeout=10) as response:
        return response.read()


def health():
    try:
        fetch("/health",lan=True)
        return True
    except Exception:
        return False


def idle():
    text = fetch("/metrics").decode()
    for name in ("num_requests_running","num_requests_waiting"):
        values = re.findall(r"^vllm:"+name+r"\{[^}]*\} ([0-9.e+]+)$",text,re.M)
        if not values or any(float(value) for value in values):
            raise RuntimeError("Production has active requests; defer cutover")


def drain():
    for _ in range(90):
        if not list(Path("/sys/class/kfd/kfd/proc").iterdir()):
            return
        time.sleep(2)
    raise RuntimeError("GPU contexts remain; never force another owner's workload")


def mainpid():
    return int(command("systemctl","--user","show","dsv4-c2","-p","MainPID","--value").strip())


def rollback(reason):
    state = read_state()
    if state.get("overlay_owned") and OVERLAY.exists():
        if hashlib.sha256(OVERLAY.read_bytes()).hexdigest() != state["overlay_sha256"]:
            raise RuntimeError("Overlay changed outside this attempt; refusing to overwrite foreign configuration")
        pid = mainpid()
        args = psutil.Process(pid).cmdline() if pid and psutil.pid_exists(pid) else []
        if state.get("stopped_by_this_run") or META["launcher"] in args or not pid:
            command("systemctl","--user","stop","dsv4-c2",timeout=180)
        OVERLAY.unlink()  # Only this attempt's matching additive overlay; old assets stay intact.
        command("systemctl","--user","daemon-reload")
    if not health() and state.get("stopped_by_this_run"):
        drain()
        command("systemctl","--user","start","dsv4-c2",timeout=900)
    if not health():
        if not state.get("stopped_by_this_run"):
            mark("config-reverted-preserving-preexisting-service-stop",committed=False,rolled_back=True,rollback_reason=reason)
            return
        raise RuntimeError("Rollback did not restore LAN health")
    mark("rolled-back-to-J35",committed=False,rolled_back=True,rollback_reason=reason)


def validate_running():
    if not health():
        raise RuntimeError("LAN health failed")
    cards = json.loads(fetch("/v1/models"))["data"]
    if not any(card["id"] == "dsv4-flash" and card["max_model_len"] == 204800 for card in cards):
        raise RuntimeError("Model identity/context changed")
    pid = mainpid()
    parent = psutil.Process(pid)
    workers = [p for p in parent.children(recursive=True) if p.name().startswith("VLLM::Worker_TP")]
    if len(workers) != 4:
        raise RuntimeError("Four production workers not found")
    boots = list(Path("/opt/deepseek-v41/build-history/rocm10/phase-c2/j16-prod/arm").glob("boot-*-"+str(pid)))
    if not boots:
        raise RuntimeError("New boot proof directory missing")
    boot = max(boots,key=lambda path:path.stat().st_mtime)
    markers = [json.loads(path.read_text()) for path in boot.glob("register-mm-*.json")]
    active = [item for item in markers if item["calls"]]
    if len(active) != 4 or any(item["sha256"] != "65c395b1b4b11950f41cd74331549174692f3b6c9e7750a4f08a792c52a1d289"
        or item["mismatches"] or not item["checked"] for item in active):
        raise RuntimeError("Qualified library/selfcheck proof missing on a worker")
    body = dict(model="dsv4-flash", messages=[dict(role="system",content="Reply exactly READY with no punctuation."),
        dict(role="user",content="Health check.")],chat_template_kwargs=dict(thinking=False),
        max_tokens=16,temperature=0,seed=0)
    request = urllib.request.Request(LAN+"/v1/chat/completions",json.dumps(body).encode(),{"Content-Type":"application/json"})
    with urllib.request.urlopen(request,timeout=90) as response:
        smoke = json.load(response)
    if smoke["choices"][0]["message"]["content"].strip() != "READY":
        raise RuntimeError("LAN inference smoke failed")
    return dict(main_pid=pid,worker_pids=[p.pid for p in workers],boot=str(boot),
                library_markers=active,smoke=smoke,lan=LAN,context_limit=204800)


if sys.argv[1:] == ["--rollback"]:
    rollback("Explicit rollback invocation")
    raise SystemExit(0)
if sys.argv[1:] == ["--recover"]:
    state = read_state()
    if state.get("committed"):
        print("REGISTER_DEPLOY independent guard: release already committed; current health="+str(health()),flush=True)
    elif state.get("overlay_owned"):
        rollback("Independent ExecStopPost recovery")
    elif not health() and state.get("stopped_by_this_run"):
        command("/bin/bash","/opt/deepseek-v41/splitk/j11_restore_guard.sh","register-deploy-no-overlay",timeout=1500)
    raise SystemExit(0)

if read_state().get("committed"):
    raise RuntimeError("Release already committed; do not duplicate a cutover")
mark("preflight",committed=False,overlay_owned=False,rolled_back=False,stopped_by_this_run=False)
try:
    command("/usr/bin/sha256sum","-c",str(PACKAGE/"MANIFEST.sha256"),timeout=60)
    if not health():
        raise RuntimeError("Existing C2 is not healthy; do not override a preexisting stop/blocker")
    if not json.loads((PACKAGE/"qualification.json").read_text())["passed"]:
        raise RuntimeError("Qualification gate missing")
    command("/bin/bash","/opt/deepseek-v41/splitk/j115_admission_gate.sh","j36-register-cutover",timeout=30)
    idle()
    if OVERLAY.exists():
        raise FileExistsError("Do not overwrite an existing production overlay")
    if hashlib.sha256(Path(META["original_dropin"]).read_bytes()).hexdigest() != META["original_dropin_sha256"]:
        raise RuntimeError("Original production configuration changed after staging")
    nonce = uuid.uuid4().hex
    content = (PACKAGE/"j36-register.conf").read_text()+"# Cutover ownership nonce: "+nonce+"\n"
    mark("installing-owned-overlay",overlay_owned=True,overlay_sha256=hashlib.sha256(content.encode()).hexdigest())
    pending = OVERLAY.with_name(OVERLAY.name+".pending-"+nonce)
    with pending.open("x") as stream:
        stream.write(content)
        stream.flush()
        os.fsync(stream.fileno())
    # Atomic publication without replacing a foreign concurrent file.
    os.link(pending,OVERLAY)
    pending.unlink()
    fragment = command("systemctl","--user","show","dsv4-c2","-p","FragmentPath","--value").strip()
    command("systemd-analyze","--user","verify",fragment,timeout=30)
    idle()
    mark("stopping-idle-J35",stopped_by_this_run=True)
    command("systemctl","--user","stop","dsv4-c2",timeout=180)
    drain()
    command("systemctl","--user","daemon-reload")
    mark("starting-qualified-J36")
    command("systemctl","--user","start","dsv4-c2",timeout=900)
    proof = validate_running()
    mark("committed-J36",committed=True,proof=proof)
except BaseException as exc:
    mark("cutover-error",error=repr(exc))
    rollback(repr(exc))
    raise
