"""One sealed J35+register candidate boot, qualification, and owned-tree cleanup."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import resource
import signal
import shutil
import subprocess
import sys
import time
import urllib.request

import psutil
from driver_vram import Sampler, snapshot

ROOT = Path(__file__).resolve().parent
KP = ROOT.parent
parser = argparse.ArgumentParser()
parser.add_argument("tag")
parser.add_argument("--prefix-cache", choices=("on", "off"), default="on")
parser.add_argument("--register", choices=("on", "off"), default="on")
parser.add_argument("--suite", choices=("correctness", "prefill"), default="correctness")
options = parser.parse_args()
if options.suite == "prefill" and options.prefix_cache != "on":
    parser.error("Prefill performance A/B requires prefix-cache=on like the J35 control")
TAG = options.tag
if not re.fullmatch(r"(?:register|baseline)-a[0-9]+", TAG):
    raise ValueError("Invalid bounded run tag")
OUT = ROOT / TAG
OUT.mkdir(exist_ok=False)
print("WINDOW_START tag=" + TAG, flush=True)
(OUT / "run-config.json").write_text(json.dumps(vars(options), indent=2))
sealed_files = ["dense_tail_model_window33.py", "dense-2d-tail-hook/sitecustomize.py", "dense-2d-tail-hook/dense_tail_hook.py", "dense-2d-hook/dense_2d_hook.py", "dense-2d-tail-policy.json", "BUILD-DENSE-TAIL-POLICY-A33.json", "build-dense-2d-a1/kp_dense_2d_a1.so", "prefill_warmup.py", "compare_200k.py", "kp_mm_register_a2.cu", "build-register-a2/kp_mm_register_a2.so",
                "register-a2-hook/kp_mm_stagger_hook.py", "model_window.py", "matched_decode.py",
                "qualify_api.py", "retrieval_protocol_probe.py", "prefill_baseline.py",
                "long_context_gate.py", "driver_vram.py", "synthetic_gate.py", "teacher_gate.py", "capacity_gate.py"]
(OUT / "source-seals.json").write_text(json.dumps({name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
                                                 for name in sealed_files}, indent=2))
VENV = "/opt/deepseek-v41/venv/bin/python"
launcher = Path("/opt/deepseek-v41/build-history/rocm10/phase-c2/serve_c2_j35.sh")
expected = "1950389eeacc91019526c0e7e3d884667efce4789f3946401105192f042a517a"
source = launcher.read_text()
if hashlib.sha256(launcher.read_bytes()).hexdigest() != expected:
    raise RuntimeError("Production launcher changed; re-inventory required")
file_limit = resource.getrlimit(resource.RLIMIT_FSIZE)[0]
required_a2a_bytes = 4096 + 2 * 4 * (48 << 20)
if file_limit != resource.RLIM_INFINITY and file_limit < required_a2a_bytes:
    raise RuntimeError("Experiment file-size limit is below the unchanged ShardQ shared-memory requirement")
(OUT / "resource-admission.json").write_text(json.dumps(dict(
    file_size_soft_limit=file_limit, required_a2a_segment_bytes=required_a2a_bytes,
    tp=4, a2a_slot_bytes=48 << 20,
), indent=2))
subprocess.run(["sha256sum", "-c", str(KP / "prod-j35/MANIFEST.sha256")], check=True, timeout=30)
subprocess.run(["/bin/bash", "/opt/deepseek-v41/splitk/j115_admission_gate.sh", TAG], check=True, timeout=30)
with urllib.request.urlopen("http://127.0.0.1:18320/metrics", timeout=10) as response:
    metrics = response.read().decode()
for name in ("num_requests_running", "num_requests_waiting"):
    values = re.findall(r"^vllm:" + name + r"\{[^}]*\} ([0-9.e+]+)$", metrics, re.M)
    if not values or any(float(value) for value in values):
        raise RuntimeError("Production has an active request; refusing window")

# Save launch provenance before the stop, leaving all production assets untouched.
(OUT / "production-launcher.txt").write_text(source)
cache_root = Path("/opt/deepseek-v41/archive") / ("k160-" + TAG)
# ZeroMQ uses a UUID-named Unix socket under TMPDIR (sockaddr_un limit 107).
if len(str(cache_root / "cache/tmp")) + 1 + 36 > 106:
    raise RuntimeError("Candidate TMPDIR would exceed the Unix socket path limit")
(OUT / "cache-provenance.json").write_text(json.dumps(dict(
    cache_root=str(cache_root), candidate_owned=True,
    reason="Short isolated cache path for ZeroMQ Unix-domain sockets",
), indent=2))
if options.suite == "prefill":
    cache_source = Path("/opt/deepseek-v41/build-history/rocm10/phase-c2/j16-prod/cache/triton")
    cache_target = cache_root / "cache/triton"
    inventory = [path for path in cache_source.rglob("*") if path.is_file()]
    total_bytes = sum(path.stat().st_size for path in inventory)
    if not cache_source.is_dir() or total_bytes > 512*1024*1024:
        raise RuntimeError("Compiled-cache snapshot unavailable or exceeds512MiB budget")
    shutil.copytree(cache_source, cache_target)
    copied = {str(path.relative_to(cache_target)): hashlib.sha256(path.read_bytes()).hexdigest()
              for path in cache_target.rglob("*") if path.is_file()}
    (OUT / "triton-cache-seed.json").write_text(json.dumps(dict(
        source=str(cache_source), destination=str(cache_target), files=len(copied), bytes=total_bytes,
        hashes=copied, method="Independent copy, no source writes or hardlinks; KV/prefix cache not copied.",
        purpose="Match production's already-compiled Triton code-cache state for performance A/B."
    ), indent=2))
changes = {
    "P=/opt/deepseek-v41/build-history/rocm10/phase-c2/j16-prod": "P=" + str(cache_root),
    "  PYTHONPATH=": "  DSV4_KP_DENSE_2D=1 DSV4_HC_HEAD_DETERMINISTIC=0 DSV4_KP_POST_CAPTURE_EMPTY_CACHE=0 DSV4_KP_PROFILE16=0 DSV4_KP_LEDGER16=0 DSV4_KP_CENSUS16=0 DSV4_KP_MM_REGISTER=" + str(int(options.register == "on")) + " PYTHONPATH=" + str(ROOT / "dense-2d-tail-hook") + ":" + str(ROOT / "register-a2-hook") + ":" + str(ROOT) + ":",
    "KP_A2A_KEY=c2-j35-shardq": "KP_A2A_KEY=k160-" + TAG,
    'ARM_OUT="$BOOT"': "ARM_OUT=" + str(OUT),
}
for old, new in changes.items():
    if source.count(old) != 1:
        raise RuntimeError("Unrecognised launcher structure: " + old)
    source = source.replace(old, new)
if options.prefix_cache == "off":
    if source.count("--enable-prefix-caching") != 1:
        raise RuntimeError("Unrecognised prefix-cache launch flag")
    source = source.replace("--enable-prefix-caching", "--no-enable-prefix-caching")
(OUT / "candidate-launcher.sh").write_text(source)
with urllib.request.urlopen("http://127.0.0.1:18320/metrics", timeout=10) as response:
    final_admission = response.read().decode()
for name in ("num_requests_running", "num_requests_waiting"):
    samples = re.findall(r"^vllm:"+name+r"\{[^}]*\} ([0-9.e+]+)$", final_admission, re.M)
    if not samples or any(float(value) for value in samples):
        raise RuntimeError("A production request arrived during preparation; refusing stop")
subprocess.run(["systemctl", "--user", "stop", "dsv4-c2"], check=True, timeout=120)
for _ in range(60):
    if not list(Path("/sys/class/kfd/kfd/proc").iterdir()):
        break
    time.sleep(2)
else:
    raise RuntimeError("KFD did not drain; refusing GPU experiment")


def interrupt(signum, frame):
    raise KeyboardInterrupt("Window interrupted: " + str(signum))


signal.signal(signal.SIGTERM, interrupt)
signal.signal(signal.SIGINT, interrupt)
with open("/tmp/dsv4-v620-performance.lock", "r+") as lock:
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    server = None
    sampler = Sampler(OUT).start()
    try:
        server = subprocess.Popen(
            ["/bin/bash", str(OUT / "candidate-launcher.sh")],
            env=dict(os.environ, PORT="18321", LOG=str(OUT / "server.log")),
        )
        deadline = time.monotonic() + 900
        while time.monotonic() < deadline:
            if server.poll() is not None:
                raise RuntimeError("Candidate exited during startup")
            try:
                with urllib.request.urlopen("http://127.0.0.1:18321/health", timeout=3) as response:
                    if response.status == 200:
                        break
            except OSError:
                pass
            time.sleep(5)
        else:
            raise TimeoutError("Candidate boot timeout")
        print("CANDIDATE_HEALTH 200", flush=True)
        dense_workers=[p for p in psutil.Process(server.pid).children(recursive=True) if p.name().startswith("VLLM::Worker_TP")]
        installed=[json.loads((OUT/("dense-2d-"+str(p.pid)+".json")).read_text()) for p in dense_workers]
        if len(installed)!=4 or any(row["sha256"]!="0037d6c2c88b8f17ad75de79dcf66c04c8b6d74276f0300d7ba4d6992352a418" or row["policy_sha256"]!="3fdf7cc14415bd6b7c95b620f82d0142c010782e756730118603e128c24f5ba6" or row["mismatches"] for row in installed):
            raise RuntimeError("Additive tail policy not installed on four workers")
        (OUT/"dense-tail-install-proof.json").write_text(json.dumps(installed,indent=2))
        subprocess.run([VENV,"-B",str(ROOT/"prefill_warmup.py"),"http://127.0.0.1:18321",str(OUT/"warmup"),TAG],check=True,timeout=300)
        warm_proof=[json.loads((OUT/("dense-2d-"+str(p.pid)+".json")).read_text()) for p in dense_workers]
        if any(row["mismatches"] or not any(key.startswith("126x") and count for key,count in row["counts"].items()) for row in warm_proof):
            raise RuntimeError("No live126-row coverage after warmup; refusing uninformative long run")
        (OUT/"dense-tail-warm-coverage.json").write_text(json.dumps(warm_proof,indent=2))
        if options.suite == "prefill":
            for repeat in range(3):
                subprocess.run([VENV, "-B", str(ROOT / "synthetic_gate.py"),
                    "http://127.0.0.1:18321", TAG + "-synthetic-r" + str(repeat)], check=True, timeout=180)
        subprocess.run([VENV, "-B", str(ROOT / "matched_decode.py"),
                        "http://127.0.0.1:18321", str(OUT / "matched-decode.json")],
                       check=True, timeout=300)
        if options.suite == "correctness":
            subprocess.run([VENV, "-B", str(ROOT / "qualify_api.py"),
                            "http://127.0.0.1:18321", TAG + "-qualification"], check=True, timeout=1800)
            tf_check = json.loads((ROOT / (TAG + "-qualification/current-baseline-comparison.json")).read_text())
            if any(not value["ref_logprob_bits_equal"] or not value["topk_bits_equal"] for value in tf_check.values()):
                raise RuntimeError("Long-context teacher-forced bitwise gate failed")
            subprocess.run([VENV, "-B", str(ROOT / "retrieval_protocol_probe.py"),
                            "http://127.0.0.1:18321", TAG + "-native-chat", "--chat-only"],
                           check=True, timeout=900)
            chat_check = json.loads((ROOT / (TAG + "-native-chat/summary.json")).read_text())
            if not chat_check["chat_59k_strict_pass"]:
                raise RuntimeError("Native59K strict retrieval gate failed")
            for mode, count in (("c1", 4), ("c3", 3), ("c4", 4)):
                subprocess.run([VENV, "-B", str(KP / "tools/real_c4_probe.py"),
                                "http://127.0.0.1:18321", str(OUT / (mode + ".json")), mode],
                               env=dict(os.environ, KP_CONC=str(count)), check=True, timeout=180)
        else:
            subprocess.run([VENV, "-B", str(ROOT / "teacher_gate.py"),
                            "http://127.0.0.1:18321", TAG + "-teacher59k"], check=True, timeout=1700)
            subprocess.run([VENV, "-B", str(ROOT / "prefill_baseline.py"),
                            "http://127.0.0.1:18321", str(OUT / "prefill"), TAG], check=True, timeout=1800)
            subprocess.run([VENV, "-B", str(ROOT / "long_context_gate.py"),
                            "http://127.0.0.1:18321", TAG + "-native-200k"], check=True, timeout=1300)
            subprocess.run([VENV,"-B",str(ROOT/"compare_200k.py"),TAG+"-native-200k"],check=True,timeout=60)
            check200k=json.loads((ROOT/(TAG+"-native-200k-vs-200k-reference.json")).read_text())
            if not all(check200k[key] for key in ("identical_input_and_sampling","both_strict_exact","token_ids_equal","generated_token_logprob_fp32_bits_equal","ordered_top5_fp32_bits_equal")):
                raise RuntimeError("Additive tail near200K exactness failed")
            subprocess.run([VENV, "-B", str(ROOT / "capacity_gate.py"),
                            "http://127.0.0.1:18321", TAG + "-capacity"], check=True, timeout=1100)
        subprocess.run([VENV, "-B", str(KP / "tools/tool_call_gate.py"),
                        "http://127.0.0.1:18321", str(OUT / "tools.json")], check=True, timeout=300)
        markers = [json.loads(path.read_text()) for path in OUT.glob("register-mm-*.json")]
        active = [value for value in markers if value["calls"]]
        if options.register == "on" and (len(active) != 4 or any(value["mismatches"] for value in markers)):
            raise RuntimeError("Missing active candidate workers or self-check failures")
        stats=[json.loads(path.read_text()) for path in OUT.glob("dense-2d-*.json")]
        active=[row for row in stats if row["selected"] and row["checked"]]
        if len(active)!=4 or any(row["mismatches"] or row["policy_sha256"]!="3fdf7cc14415bd6b7c95b620f82d0142c010782e756730118603e128c24f5ba6" for row in active):
            raise RuntimeError("Additive tail actual-input checks failed")
        (OUT/"dense-tail-actual-worker-proof.json").write_text(json.dumps(active,indent=2))
        print("CANDIDATE_TESTS_COMPLETED", flush=True)
    finally:
        sampler.stop()
        if server is not None:
            try:
                parent = psutil.Process(server.pid)
                owned = parent.children(recursive=True) + [parent]
            except psutil.NoSuchProcess:
                owned = []
            for process in owned:
                try:
                    process.terminate()
                except psutil.NoSuchProcess:
                    pass
            _, alive = psutil.wait_procs(owned, timeout=15)
            for process in alive:
                try:
                    process.kill()
                except psutil.NoSuchProcess:
                    pass
            psutil.wait_procs(alive, timeout=10)
            server.wait(timeout=10)
        print("CANDIDATE_OWNED_TREE_CLEANED", flush=True)
        (OUT / "driver-vram-after-cleanup.json").write_text(json.dumps(snapshot(), indent=2))
