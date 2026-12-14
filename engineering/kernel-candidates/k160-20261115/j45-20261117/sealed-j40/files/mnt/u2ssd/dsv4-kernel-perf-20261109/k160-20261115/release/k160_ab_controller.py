"""Bounded matched 131K/200K A/B: sealed J36 versus packaged J40 release."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import time
import urllib.request

ROOT = Path(__file__).resolve().parent.parent
KP = ROOT.parent
RELEASE = ROOT / "release"
sys.path.insert(0, str(KP))
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(RELEASE))

import psutil
from driver_vram import Sampler, snapshot
import launcher_build

SITE = RELEASE / "site"
TAG = "register-a41"
OUT = ROOT / TAG
CACHE = Path("/opt/deepseek-v41/archive") / ("k160-" + TAG)
PROOFS = OUT / "worker-proofs"
VENV = "/opt/deepseek-v41/venv/bin/python"
PROD_LAUNCHER = Path("/opt/deepseek-v41/build-history/rocm10/phase-c2/serve_c2_j36_register.sh")
PROD_LAUNCHER_SHA = "f2e1514b5d5da718392542a9899309ccd1938c2d84dd68e5c51a36f5ed57e537"
SIZES = (131072, 200000)

if OUT.exists():
    raise SystemExit("Refusing to reuse tag directory")
OUT.mkdir(parents=True)
PROOFS.mkdir(parents=True)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def metrics():
    with urllib.request.urlopen("http://127.0.0.1:18320/metrics", timeout=10) as r:
        return r.read().decode()


def idle():
    text = metrics()
    for name in ("num_requests_running", "num_requests_waiting"):
        values = re.findall(r"^vllm:" + name + r"\{[^}]*\} ([0-9.e+]+)$", text, re.M)
        if not values or any(float(v) for v in values):
            raise RuntimeError("Scheduler busy; refusing window: " + name)


def health(base):
    try:
        with urllib.request.urlopen(base + "/health", timeout=3) as r:
            return r.status == 200
    except OSError:
        return False


def wait_health(base, seconds):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if health(base):
            return
        time.sleep(5)
    raise TimeoutError("health timeout " + base)


def kill_tree(process):
    try:
        parent = psutil.Process(process.pid)
        owned = parent.children(recursive=True) + [parent]
    except psutil.NoSuchProcess:
        owned = []
    for child in owned:
        try:
            child.terminate()
        except psutil.NoSuchProcess:
            pass
    _, alive = psutil.wait_procs(owned, timeout=15)
    for child in alive:
        try:
            child.kill()
        except psutil.NoSuchProcess:
            pass
    psutil.wait_procs(alive, timeout=10)
    process.wait(timeout=10)


# preflight
if sha(PROD_LAUNCHER) != PROD_LAUNCHER_SHA:
    raise RuntimeError("Sealed J36 launcher changed")
subprocess.run(["sha256sum", "-c", str(KP / "prod-j35/MANIFEST.sha256")], check=True, timeout=60)
subprocess.run(["sha256sum", "-c", str(KP / "prod-j36-register/MANIFEST.sha256")], check=True, timeout=60)
subprocess.run(["sha256sum", "-c", str(RELEASE / "MANIFEST.sha256")], check=True, timeout=60)
subprocess.run(["/bin/bash", "/opt/deepseek-v41/splitk/j115_admission_gate.sh", TAG],
               check=True, timeout=60)
idle()
(OUT / "production-launcher.txt").write_text(PROD_LAUNCHER.read_text())

source_cache = Path("/opt/deepseek-v41/build-history/rocm10/phase-c2/j16-prod/cache/triton")
inventory = [p for p in source_cache.rglob("*") if p.is_file()]
total = sum(p.stat().st_size for p in inventory)
if not source_cache.is_dir() or total > 512 * 1024 * 1024:
    raise RuntimeError("Triton cache snapshot unavailable or too large")
shutil.copytree(source_cache, CACHE / "cache/triton")
(OUT / "triton-cache-seed.json").write_text(json.dumps(dict(
    source=str(source_cache), destination=str(CACHE / "cache/triton"),
    files=len(inventory), bytes=total), indent=2))

sealed = PROD_LAUNCHER.read_text()
baseline_text, baseline_env = launcher_build.build(sealed, cache_root=CACHE, out=OUT, a2a_key="k160-" + TAG)
(OUT / "baseline-launcher.sh").write_text(baseline_text)
candidate_text, candidate_env = launcher_build.build(
    sealed, site=SITE, proof_dir=PROOFS, cache_root=CACHE, out=OUT, a2a_key="k160-" + TAG)
(OUT / "candidate-launcher.sh").write_text(candidate_text)
(OUT / "launcher-diff.json").write_text(json.dumps(dict(
    baseline=baseline_env, candidate=candidate_env), indent=2))

idle()
subprocess.run(["systemctl", "--user", "stop", "dsv4-c2"], check=True, timeout=180)
for _ in range(90):
    if not list(Path("/sys/class/kfd/kfd/proc").iterdir()):
        break
    time.sleep(2)
else:
    raise RuntimeError("KFD did not drain")


def interrupt(signum, frame):
    raise KeyboardInterrupt("window interrupted: " + str(signum))


signal.signal(signal.SIGTERM, interrupt)
signal.signal(signal.SIGINT, interrupt)
report = dict(tag=TAG, sizes=list(SIZES), gates={}, passed=False)


def launch(launcher, log):
    return subprocess.Popen(["/bin/bash", str(launcher)],
                            env=dict(os.environ, PORT="18321", LOG=str(log)))


def prefill(arm):
    subprocess.run([VENV, "-B", str(ROOT / "prefill_warmup.py"),
                    "http://127.0.0.1:18321", str(OUT / (arm + "-warmup")), TAG + "-" + arm],
                   check=True, timeout=400)
    subprocess.run([VENV, "-B", str(RELEASE / "prefill_points.py"),
                    "http://127.0.0.1:18321", str(OUT / (arm + "-prefill")), arm,
                    *map(str, SIZES)], check=True, timeout=1800)


def verify_workers(server):
    pids = [p for p in psutil.Process(server.pid).children(recursive=True)
            if p.name().startswith("VLLM::Worker_TP")]
    proofs = []
    for pid in pids:
        path = PROOFS / ("k160-dense2d-worker-" + str(pid.pid) + ".json")
        if not path.exists():
            raise RuntimeError("missing worker proof " + str(path))
        proofs.append(json.loads(path.read_text()))
    if len(proofs) != 4:
        raise RuntimeError("expected four worker proofs")
    for row in proofs:
        if (row["sha256"] != "0037d6c2c88b8f17ad75de79dcf66c04c8b6d74276f0300d7ba4d6992352a418"
                or row["policy_sha256"] != "3fdf7cc14415bd6b7c95b620f82d0142c010782e756730118603e128c24f5ba6"
                or row["mismatches"] or not row["selected"]):
            raise RuntimeError("worker activation mismatch")
    (OUT / "worker-activation-proof.json").write_text(json.dumps(proofs, indent=2))
    return proofs


try:
    with open("/tmp/dsv4-v620-performance.lock", "r+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        sampler = Sampler(OUT).start()
        try:
            server = launch(OUT / "baseline-launcher.sh", OUT / "baseline-server.log")
            try:
                wait_health("http://127.0.0.1:18321", 900)
                print("BASELINE_HEALTH 200", flush=True)
                prefill("j36-control")
                print("BASELINE_PREFILL_OK", flush=True)
            finally:
                kill_tree(server)
                print("BASELINE_CLEANED", flush=True)
            server = launch(OUT / "candidate-launcher.sh", OUT / "candidate-server.log")
            try:
                wait_health("http://127.0.0.1:18321", 900)
                print("CANDIDATE_HEALTH 200", flush=True)
                prefill("candidate")
                proofs = verify_workers(server)
                report["gates"]["G2_worker_activation"] = dict(
                    passed=True, workers=len(proofs), selected=[r["selected"] for r in proofs])
                print("CANDIDATE_PREFILL_OK", flush=True)
            finally:
                kill_tree(server)
                print("CANDIDATE_CLEANED", flush=True)
        finally:
            sampler.stop()
            (OUT / "driver-vram-after-cleanup.json").write_text(json.dumps(snapshot(), indent=2))
finally:
    try:
        (OUT / "audit-partial.json").write_text(json.dumps(report, indent=2))
    except Exception:
        pass
    subprocess.run(["systemctl", "--user", "start", "dsv4-c2"], check=False, timeout=180)
    wait_health("http://127.0.0.1:18320", 1800)
    print("PRODUCTION_RESTORED 200", flush=True)

# G6 restoration verification
prod_pid = None
for process in psutil.process_iter(["pid", "cmdline"]):
    try:
        cmd = " ".join(process.info["cmdline"] or [])
        if "vllm.entrypoints.cli.main" in cmd and "--port 18320" in cmd:
            prod_pid = process.info["pid"]
            break
    except psutil.Error:
        continue
if prod_pid is None:
    raise RuntimeError("production backend not found after restore")
workers = [p for p in psutil.Process(prod_pid).children(recursive=True)
           if p.name().startswith("VLLM::Worker_TP")]
with urllib.request.urlopen("http://127.0.0.1:18320/v1/models", timeout=10) as r:
    model = json.load(r)["data"][0]
g6 = dict(workers=len(workers), model=model["id"], max_model_len=model["max_model_len"],
          lan_health=health("http://gitea.invalid"),
          launcher_sha256=sha(PROD_LAUNCHER), launcher_expected=PROD_LAUNCHER_SHA,
          plugin_env_present=("DSV4_K160_DENSE2D" in PROD_LAUNCHER.read_text()))
report["gates"]["G6_restoration"] = g6
if len(workers) != 4 or model["id"] != "dsv4-flash" or model["max_model_len"] != 204800:
    raise RuntimeError("G6 verification failed " + repr(g6))
if g6["plugin_env_present"]:
    raise RuntimeError("restored launcher unexpectedly contains plugin env")

baseline = {s: json.loads((OUT / "j36-control-prefill" / f"j36-control-prefill-{s}.json").read_text())
            for s in SIZES}
candidate = {s: json.loads((OUT / "candidate-prefill" / f"candidate-prefill-{s}.json").read_text())
             for s in SIZES}
perf = {}
for s in SIZES:
    b, c = baseline[s]["prefill_tok_s"], candidate[s]["prefill_tok_s"]
    perf[str(s)] = dict(j36_tok_s=b, candidate_tok_s=c, gain_pct=100 * (c / b - 1))
report["gates"]["G5_performance"] = perf
report["passed"] = bool(all(v["gain_pct"] > 0 for v in perf.values())
                        and report["gates"].get("G2_worker_activation", {}).get("passed")
                        and g6["workers"] == 4)
(OUT / "audit.json").write_text(json.dumps(report, indent=2))
print("AUDIT " + json.dumps(dict(passed=report["passed"], perf=perf)), flush=True)
