"""Bounded matched A/B: sealed J36 control versus the native-plugin release package.

Phases: preflight -> stop production -> J36 arm (131K/200K) -> release arm (all gates)
-> restore sealed J36 -> verify. Writes every gate result under OUT.
"""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import resource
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
TAG = "register-a40"
OUT = ROOT / TAG
CACHE = Path("/opt/deepseek-v41/archive") / ("k160-" + TAG)
PROOFS = OUT / "worker-proofs"
VENV = "/opt/deepseek-v41/venv/bin/python"
PROD_LAUNCHER = Path("/opt/deepseek-v41/build-history/rocm10/phase-c2/serve_c2_j36_register.sh")
PROD_LAUNCHER_SHA = "f2e1514b5d5da718392542a9899309ccd1938c2d84dd68e5c51a36f5ed57e537"
LIB_SHA = "0037d6c2c88b8f17ad75de79dcf66c04c8b6d74276f0300d7ba4d6992352a418"
POLICY_SHA = "3fdf7cc14415bd6b7c95b620f82d0142c010782e756730118603e128c24f5ba6"
PREFILL_SIZES = (8192, 32768, 59000, 131072, 200000)
CONTROL_SIZES = (131072, 200000)

if OUT.exists():
    raise SystemExit("Refusing to reuse existing tag directory: " + str(OUT))
OUT.mkdir(parents=True)
PROOFS.mkdir(parents=True)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def metrics(base="http://127.0.0.1:18320"):
    with urllib.request.urlopen(base + "/metrics", timeout=10) as response:
        return response.read().decode()


def idle(base="http://127.0.0.1:18320"):
    text = metrics(base)
    for name in ("num_requests_running", "num_requests_waiting"):
        values = re.findall(r"^vllm:" + name + r"\{[^}]*\} ([0-9.e+]+)$", text, re.M)
        if not values or any(float(value) for value in values):
            raise RuntimeError("Scheduler busy; refusing window: " + name)
    return text


def health(base, timeout=3):
    try:
        with urllib.request.urlopen(base + "/health", timeout=timeout) as response:
            return response.status == 200
    except OSError:
        return False


def wait_health(base, seconds):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if health(base):
            return
        time.sleep(5)
    raise TimeoutError("Health timeout: " + base)


def worker_pids(parent_pid):
    return [p for p in psutil.Process(parent_pid).children(recursive=True)
            if p.name().startswith("VLLM::Worker_TP")]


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


# ---------------------------------------------------------------- preflight
if sha(PROD_LAUNCHER) != PROD_LAUNCHER_SHA:
    raise RuntimeError("Production J36 launcher changed")
subprocess.run(["sha256sum", "-c", str(KP / "prod-j35/MANIFEST.sha256")], check=True, timeout=60)
subprocess.run(["sha256sum", "-c", str(KP / "prod-j36-register/MANIFEST.sha256")], check=True, timeout=60)
subprocess.run(["sha256sum", "-c", str(RELEASE / "MANIFEST.sha256")], check=True, timeout=60)
file_limit = resource.getrlimit(resource.RLIMIT_FSIZE)[0]
required_a2a = 4096 + 2 * 4 * (48 << 20)
if file_limit != resource.RLIM_INFINITY and file_limit < required_a2a:
    raise RuntimeError("File-size limit below ShardQ requirement")
subprocess.run(["/bin/bash", "/opt/deepseek-v41/splitk/j115_admission_gate.sh", TAG],
               check=True, timeout=60)
idle()
(OUT / "production-launcher.txt").write_text(PROD_LAUNCHER.read_text())
(OUT / "resource-admission.json").write_text(json.dumps(dict(
    file_size_soft_limit=file_limit, required_a2a_segment_bytes=required_a2a), indent=2))

# ------------------------------------------------------------- cache seeding
if len(str(CACHE / "cache/tmp")) + 1 + 36 > 106:
    raise RuntimeError("TMPDIR exceeds Unix socket path limit")
source_cache = Path("/opt/deepseek-v41/build-history/rocm10/phase-c2/j16-prod/cache/triton")
inventory = [p for p in source_cache.rglob("*") if p.is_file()]
total = sum(p.stat().st_size for p in inventory)
if not source_cache.is_dir() or total > 512 * 1024 * 1024:
    raise RuntimeError("Triton cache snapshot unavailable or too large")
shutil.copytree(source_cache, CACHE / "cache/triton")
copied = {str(p.relative_to(CACHE / "cache/triton")): sha(p) for p in (CACHE / "cache/triton").rglob("*") if p.is_file()}
(OUT / "triton-cache-seed.json").write_text(json.dumps(dict(
    source=str(source_cache), destination=str(CACHE / "cache/triton"),
    files=len(copied), bytes=total, hashes=copied,
    method="Independent copy, no source writes or hardlinks; KV/prefix cache not copied.",
    purpose="Identical compiled-code state for both A/B arms."), indent=2))

# ------------------------------------------------------------ launcher builds
sealed = PROD_LAUNCHER.read_text()

baseline_text, baseline_env = launcher_build.build(
    sealed, cache_root=CACHE, out=OUT, a2a_key="k160-" + TAG)
(OUT / "baseline-launcher.sh").write_text(baseline_text)
(OUT / "baseline-launcher-environment.json").write_text(json.dumps(baseline_env, indent=2))

candidate_text, candidate_env = launcher_build.build(
    sealed, site=SITE, proof_dir=PROOFS, cache_root=CACHE, out=OUT, a2a_key="k160-" + TAG)
(OUT / "candidate-launcher.sh").write_text(candidate_text)
(OUT / "candidate-launcher-environment.json").write_text(json.dumps(candidate_env, indent=2))
(OUT / "launcher-diff.json").write_text(json.dumps(dict(
    baseline_sha256=sha(OUT / "baseline-launcher.sh"),
    candidate_sha256=sha(OUT / "candidate-launcher.sh"),
    baseline_only_intended=bool(baseline_env["executable_and_model_arguments_unchanged"]),
    candidate_only_intended=bool(candidate_env["executable_and_model_arguments_unchanged"])), indent=2))

# --------------------------------------------------------------- stop production
idle()
subprocess.run(["systemctl", "--user", "stop", "dsv4-c2"], check=True, timeout=180)
for _ in range(90):
    if not list(Path("/sys/class/kfd/kfd/proc").iterdir()):
        break
    time.sleep(2)
else:
    raise RuntimeError("KFD did not drain; refusing experiment")


def interrupt(signum, frame):
    raise KeyboardInterrupt("Window interrupted: " + str(signum))


signal.signal(signal.SIGTERM, interrupt)
signal.signal(signal.SIGINT, interrupt)
report = dict(tag=TAG, phases={}, gates={}, passed=False)


def run_gate(name, args, timeout, env=None):
    print("GATE_START " + name, flush=True)
    subprocess.run(args, check=True, timeout=timeout, env=env)
    print("GATE_OK " + name, flush=True)


def launch(launcher, log):
    return subprocess.Popen(["/bin/bash", str(launcher)],
                            env=dict(os.environ, PORT="18321", LOG=str(log)))


def check_release_workers(server, require_m126=False):
    pids = worker_pids(server.pid)
    proofs = []
    for pid in pids:
        path = PROOFS / ("k160-dense2d-worker-" + str(pid.pid) + ".json")
        if not path.exists():
            raise RuntimeError("Missing worker proof: " + str(path))
        proofs.append(json.loads(path.read_text()))
    if len(proofs) != 4:
        raise RuntimeError("Expected four worker proofs, got " + str(len(proofs)))
    for row in proofs:
        if row["sha256"] != LIB_SHA or row["policy_sha256"] != POLICY_SHA:
            raise RuntimeError("Worker asset identity mismatch")
        if row["mismatches"]:
            raise RuntimeError("Worker self-check mismatch")
        if not row["selected"]:
            raise RuntimeError("Worker never selected the qualified path")
        if require_m126 and not any(key.startswith("126x") and count
                                    for key, count in row["counts"].items()):
            raise RuntimeError("Worker has no M=126 coverage")
    runtime = []
    for pid in pids:
        path = PROOFS / ("k160-runtime-" + str(pid.pid) + "-after-capture.json")
        if not path.exists():
            raise RuntimeError("Missing runtime proof: " + str(path))
        runtime.append(json.loads(path.read_text()))
    for row in runtime:
        cfg = row["configuration"]
        if (cfg["tp"], cfg["max_model_len"], cfg["max_num_seqs"], cfg["max_num_batched_tokens"],
                cfg["speculative_tokens"]) != (4, 204800, 4, 512, 3):
            raise RuntimeError("Runtime configuration mismatch: " + repr(cfg))
        if row["deterministic_algorithms"]:
            raise RuntimeError("Deterministic algorithms must remain disabled")
        if row["runtime_flags"]["DSV4_KP_MM_REGISTER"] != "1":
            raise RuntimeError("Qualified register kernel not enabled")
        for name in ("DSV4_KP_DENSE_2D", "DSV4_HC_HEAD_DETERMINISTIC", "DSV4_KP_POST_CAPTURE_EMPTY_CACHE",
                     "DSV4_KP_PROFILE16", "DSV4_KP_LEDGER16", "DSV4_KP_CENSUS16", "DSV4_LP_OBSERVER"):
            if row["runtime_flags"][name] != "0":
                raise RuntimeError("Unexpected experimental flag: " + name)
    (OUT / "worker-activation-proof.json").write_text(json.dumps(dict(
        workers=proofs, runtime=runtime), indent=2))
    return proofs, runtime


try:
    with open("/tmp/dsv4-v620-performance.lock", "r+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        sampler = Sampler(OUT).start()
        try:
            # ------------------------------------------------ Phase A: J36 control
            server = launch(OUT / "baseline-launcher.sh", OUT / "baseline-server.log")
            try:
                wait_health("http://127.0.0.1:18321", 900)
                print("BASELINE_HEALTH 200", flush=True)
                run_gate("baseline-warmup", [VENV, "-B", str(ROOT / "prefill_warmup.py"),
                         "http://127.0.0.1:18321", str(OUT / "baseline-warmup"), TAG + "-baseline"], 400)
                run_gate("baseline-prefill", [VENV, "-B", str(RELEASE / "prefill_points.py"),
                         "http://127.0.0.1:18321", str(OUT / "baseline-prefill"), "j36-control",
                         *map(str, CONTROL_SIZES)], 1800)
                report["phases"]["j36_control"] = "completed"
            finally:
                kill_tree(server)
                print("BASELINE_CLEANED", flush=True)

            # -------------------------------------------- Phase B: release package
            server = launch(OUT / "candidate-launcher.sh", OUT / "candidate-server.log")
            try:
                wait_health("http://127.0.0.1:18321", 900)
                print("CANDIDATE_HEALTH 200", flush=True)
                run_gate("warmup", [VENV, "-B", str(ROOT / "prefill_warmup.py"),
                         "http://127.0.0.1:18321", str(OUT / "warmup"), TAG], 400)
                proofs, runtime = check_release_workers(server)
                report["gates"]["G2_worker_activation"] = dict(
                    passed=True, workers=len(proofs),
                    selected=[row["selected"] for row in proofs],
                    m126=[{k: v for k, v in row["counts"].items() if k.startswith("126x")} for row in proofs])
                run_gate("teacher85", [VENV, "-B", str(ROOT / "teacher_gate.py"),
                         "http://127.0.0.1:18321", TAG + "-teacher59k"], 1800)
                teacher = json.loads((ROOT / (TAG + "-teacher59k/comparison.json")).read_text())
                report["gates"]["G3_teacher"] = teacher
                run_gate("near200k", [VENV, "-B", str(ROOT / "long_context_gate.py"),
                         "http://127.0.0.1:18321", TAG + "-native-200k"], 1500)
                run_gate("near200k-compare", [VENV, "-B", str(ROOT / "compare_200k.py"),
                         TAG + "-native-200k"], 120)
                compare = json.loads((ROOT / (TAG + "-native-200k-vs-200k-reference.json")).read_text())
                report["gates"]["G3_near200k"] = compare
                run_gate("capacity", [VENV, "-B", str(ROOT / "capacity_gate.py"),
                         "http://127.0.0.1:18321", TAG + "-capacity"], 1300)
                capacity = json.loads((ROOT / (TAG + "-capacity/result.json")).read_text())["summary"]
                report["gates"]["G4_capacity"] = capacity
                run_gate("tools", [VENV, "-B", str(RELEASE / "tool_smoke.py"),
                         "http://127.0.0.1:18321", str(OUT / "tools.json")], 400)
                report["gates"]["G4_tools"] = json.loads((OUT / "tools.json").read_text())
                run_gate("matched-decode", [VENV, "-B", str(ROOT / "matched_decode.py"),
                         "http://127.0.0.1:18321", str(OUT / "matched-decode.json")], 400)
                run_gate("candidate-prefill", [VENV, "-B", str(RELEASE / "prefill_points.py"),
                         "http://127.0.0.1:18321", str(OUT / "candidate-prefill"), "candidate",
                         *map(str, PREFILL_SIZES)], 1800)
                final_proofs, final_runtime = check_release_workers(server, require_m126=True)
                report["gates"]["G2_worker_activation"].update(
                    selected=[row["selected"] for row in final_proofs],
                    checked=[row["checked"] for row in final_proofs],
                    counts=[row["counts"] for row in final_proofs],
                    m126=[{k: v for k, v in row["counts"].items() if k.startswith("126x")}
                          for row in final_proofs],
                    final_verified=True)
                report["phases"]["release_package"] = "completed"
            finally:
                kill_tree(server)
                print("CANDIDATE_OWNED_TREE_CLEANED", flush=True)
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

# ------------------------------------------------------------- G6 restoration
prod_pid = None
for process in psutil.process_iter(["pid", "name", "cmdline"]):
    try:
        cmd = " ".join(process.info["cmdline"] or [])
        if "vllm.entrypoints.cli.main" in cmd and "--port 18320" in cmd:
            prod_pid = process.info["pid"]
            break
    except psutil.Error:
        continue
if prod_pid is None:
    raise RuntimeError("Production backend not found after restore")
pids = worker_pids(prod_pid)
with urllib.request.urlopen("http://127.0.0.1:18320/v1/models", timeout=10) as response:
    models = json.load(response)
model = models["data"][0]
g6 = dict(workers=len(pids), model_id=model["id"], max_model_len=model["max_model_len"],
          lan_health=health("http://gitea.invalid"),
          launcher_sha256=sha(PROD_LAUNCHER), launcher_expected=PROD_LAUNCHER_SHA,
          plugin_env_present=("DSV4_K160_DENSE2D" in PROD_LAUNCHER.read_text()))
report["gates"]["G6_restoration"] = g6
if len(pids) != 4 or model["id"] != "dsv4-flash" or model["max_model_len"] != 204800:
    raise RuntimeError("G6 restoration verification failed: " + repr(g6))
if g6["plugin_env_present"]:
    raise RuntimeError("Restored J36 launcher unexpectedly contains plugin env")

# --------------------------------------------------------------- G5 comparison
baseline = {size: json.loads((OUT / "baseline-prefill" / f"j36-control-prefill-{size}.json").read_text())
            for size in CONTROL_SIZES}
candidate = {size: json.loads((OUT / "candidate-prefill" / f"candidate-prefill-{size}.json").read_text())
             for size in PREFILL_SIZES}
perf = {}
for size in CONTROL_SIZES:
    b, c = baseline[size]["prefill_tok_s"], candidate[size]["prefill_tok_s"]
    perf[str(size)] = dict(j36_tok_s=b, candidate_tok_s=c, gain_pct=100 * (c / b - 1))
decode = json.loads((OUT / "matched-decode.json").read_text())
report["gates"]["G5_performance"] = dict(matched=perf, candidate_all_sizes={
    str(size): candidate[size]["prefill_tok_s"] for size in PREFILL_SIZES},
    matched_decode=decode)

gates = report["gates"]
passed = (gates["G2_worker_activation"]["passed"]
          and gates["G3_teacher"]["all_exact"]
          and gates["G3_near200k"]["both_strict_exact"]
          and gates["G3_near200k"]["token_ids_equal"]
          and gates["G3_near200k"]["generated_token_logprob_fp32_bits_equal"]
          and gates["G3_near200k"]["ordered_top5_fp32_bits_equal"]
          and gates["G3_near200k"]["identical_input_and_sampling"]
          and gates["G4_capacity"]["pass"]
          and gates["G4_tools"]["all_ok"]
          and all(row["gain_pct"] > 0 for row in perf.values()))
report["passed"] = bool(passed)
report["perf_min_gain_pct"] = min(row["gain_pct"] for row in perf.values())
(OUT / "audit.json").write_text(json.dumps(report, indent=2))
print("AUDIT " + json.dumps(dict(passed=report["passed"], perf=perf,
                                 min_gain_pct=report["perf_min_gain_pct"])), flush=True)
