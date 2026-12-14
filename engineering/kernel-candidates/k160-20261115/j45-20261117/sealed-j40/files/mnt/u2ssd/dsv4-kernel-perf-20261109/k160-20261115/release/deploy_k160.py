"""Controlled deployment of the qualified K160 dense2D release with automatic rollback.

Only run after the qualification controller has written audit.json with passed=true.
"""
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
import urllib.request
import verify_workers as workers

ROOT = Path(__file__).resolve().parent
KP = ROOT.parent
SITE = ROOT / "site"
VENV = "/opt/deepseek-v41/venv/bin/python"
LAN = "http://gitea.invalid"
LOCAL = "http://127.0.0.1:18320"
DROPIN_LIVE = Path("/opt/deepseek-v41/host/.config/systemd/user/dsv4-c2.service.d/j40-k160-dense2d.conf")
DROPIN_STAGED = ROOT / "j40-k160-dense2d.conf"
PROOF_DIR = Path("/opt/deepseek-v41/build-history/rocm10/phase-c2/j16-prod/k160-proofs")
UNIT_DIR = Path("/opt/deepseek-v41/host/.config/systemd/user/dsv4-c2.service.d")
REPORT = ROOT / "DEPLOY-20261117.json"
ATTEMPT = os.environ.get("K160_DEPLOY_ATTEMPT", "deploy-a44")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run(args, check=True, timeout=300, env=None):
    return subprocess.run(args, check=check, timeout=timeout, env=env,
                          capture_output=True, text=True)


def metrics():
    with urllib.request.urlopen(LOCAL + "/metrics", timeout=10) as response:
        return response.read().decode()


def idle():
    text = metrics()
    for name in ("num_requests_running", "num_requests_waiting"):
        values = re.findall(r"^vllm:" + name + r"\{[^}]*\} ([0-9.e+]+)$", text, re.M)
        if not values or any(float(v) for v in values):
            raise RuntimeError("Scheduler busy; refusing deployment: " + name)


def health(base, timeout=3):
    try:
        with urllib.request.urlopen(base + "/health", timeout=timeout) as r:
            return r.status == 200
    except OSError:
        return False


def wait_health(base, seconds):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if health(base):
            return True
        time.sleep(5)
    return False


def service_state():
    text = run(["systemctl", "--user", "show", "dsv4-c2", "-p", "ActiveState",
                "-p", "SubState", "-p", "InvocationID"]).stdout
    return dict(line.split("=", 1) for line in text.splitlines() if "=" in line)


def wait_new_service(previous, seconds=900):
    """Do not mistake the old server's HTTP 200 for a completed restart."""
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        state = service_state()
        if (state.get("InvocationID") != previous and state.get("InvocationID") and
                state.get("ActiveState") == "active" and state.get("SubState") == "running" and
                health(LOCAL) and health(LAN)):
            return state
        if state.get("ActiveState") == "failed":
            raise RuntimeError("Service failed during restart: " + repr(state))
        time.sleep(2)
    raise RuntimeError("New service invocation did not become healthy within budget")


def model_info():
    with urllib.request.urlopen(LOCAL + "/v1/models", timeout=10) as r:
        return json.load(r)["data"][0]


def gpu_pids():
    root = Path("/sys/class/kfd/kfd/proc")
    return sorted(int(p.name) for p in root.iterdir() if p.name.isdigit()) if root.is_dir() else []


def cgroup_of(pid):
    try:
        for line in Path("/proc/%d/cgroup" % pid).read_text().splitlines():
            if line.startswith("0::"):
                return line[3:]
    except OSError:
        pass
    return ""


def foreign_gpu_processes():
    main = run(["systemctl", "--user", "show", "dsv4-c2", "-p", "ControlGroup"]).stdout.strip()
    group = main.split("=", 1)[1] if "=" in main else ""
    foreign = []
    for pid in gpu_pids():
        cg = cgroup_of(pid)
        if not group or group not in cg:
            foreign.append(dict(pid=pid, cgroup=cg))
    return foreign


def verify_deployment():
    info = model_info()
    if info["id"] != "dsv4-flash" or info["max_model_len"] != 204800:
        raise RuntimeError("Model identity/context mismatch: " + repr(info))
    if not health(LAN) or not health(LOCAL):
        raise RuntimeError("Health endpoint failed")
    proof = workers.check(PROOF_DIR, wait_s=60)
    return dict(model=info["id"], max_model_len=info["max_model_len"],
                lan_health=health(LAN), phase_a=proof)


def activation_command(out):
    """Reuse the exact A40 warmup, not a guessed TP-to-dense row mapping."""
    protocol = json.loads((KP / "register-a40-warmup-protocol.json").read_text())
    if sha(KP / "prefill_baseline.py") != protocol["base_sha256"]:
        raise RuntimeError("A40 activation workload source changed")
    if (protocol["warmup_tokens"], protocol["seed_offset"]) != (8192, 1000003):
        raise RuntimeError("Unexpected A40 activation protocol")
    proof = json.loads((KP / "register-a40/worker-activation-proof.json").read_text())
    if len(proof["workers"]) != 4:
        raise RuntimeError("A40 activation evidence does not contain four workers")
    for row in proof["workers"]:
        if (row["sha256"] != workers.LIB_SHA or row["policy_sha256"] != workers.POLICY_SHA or
                row["recording_selected"] or row["mismatches"] or
                not all(row["counts"].get(k, 0) > 0 for k in workers.M126)):
            raise RuntimeError("A40 evidence does not prove the activation workload")
    protocol.update(source="prefill_warmup.py", source_sha256=sha(KP / "prefill_warmup.py"),
                    a40_evidence="register-a40/worker-activation-proof.json",
                    a40_prompt_ids_sha256=json.loads((KP / "register-a40/warmup/register-a40-prefill-8192.json").read_text())["prompt_ids_sha256"])
    return [VENV, "-B", str(KP / "prefill_warmup.py"), LOCAL,
            str(out / "activation"), ATTEMPT + "-activation"], protocol


def activation(startup):
    """Real inference: DSpark 512-2=510 target rows, chunked as 128*3+126."""
    out = REPORT.parent
    args, protocol = activation_command(out)
    workload = dict(started=time.time(), completed=False, timed_out=False, returncode=None,
                    prompt_tokens=8192, protocol=protocol,
                    rationale="Exact proven A40 8K warmup; DSpark input budget512 minus2 draft slots -> target510; dense row chunks128/128/128/126")
    try:
        result = run(args, timeout=180)
        workload.update(returncode=result.returncode, completed=True)
        (out / "activation-client.log").write_text(result.stdout + result.stderr)
    except subprocess.TimeoutExpired:
        workload["timed_out"] = True
        raise
    except subprocess.CalledProcessError as exc:
        workload["returncode"] = exc.returncode
        (out / "activation-client.log").write_text((exc.stdout or "") + (exc.stderr or ""))
        raise
    finally:
        workload["finished"] = time.time()
        (out / "activation-workload.json").write_text(json.dumps(workload, indent=2))
    request = json.loads((out / "activation" / (ATTEMPT + "-activation-prefill-8192.json")).read_text())
    if request["prompt_ids_sha256"] != protocol["a40_prompt_ids_sha256"] or request["usage"]["completion_tokens"] != 8:
        raise RuntimeError("Activation request differs from proven A40 token payload/output length")
    proof = workers.check(PROOF_DIR, wait_s=10, baseline=startup, workload=workload)
    (out / "worker-execution.json").write_text(json.dumps(proof, indent=2))
    return dict(workload=workload, phase_c=proof)


def smoke():
    results = {}
    out = REPORT.parent
    run([VENV, "-B", str(ROOT / "tool_smoke.py"), LOCAL, str(out / "tools.json")], timeout=600)
    results["tools"] = json.loads((out / "tools.json").read_text())
    if not results["tools"]["all_ok"]:
        raise RuntimeError("Post-deploy tool smoke failed")
    teacher_tag = ATTEMPT + "-teacher59k"
    run([VENV, "-B", str(ROOT.parent / "teacher_gate.py"), LOCAL, teacher_tag], timeout=1800)
    teacher = json.loads((ROOT.parent / teacher_tag / "comparison.json").read_text())
    results["teacher85"] = teacher
    if not teacher["all_exact"]:
        raise RuntimeError("Post-deploy teacher-forced bitwise smoke failed")
    run([VENV, "-B", str(ROOT / "prefill_points.py"), LOCAL, str(out / "prefill"),
          "deploy", "8192"], timeout=600)
    prefill = json.loads((out / "prefill/deploy-prefill-8192.json").read_text())
    results["prefill_8k_tok_s"] = prefill["prefill_tok_s"]
    body = json.dumps(dict(model="dsv4-flash", messages=[
        dict(role="user", content="List the first twenty prime numbers, one per line.")],
         max_tokens=96, temperature=0, stream=True,
         seed=0, return_token_ids=True, stream_options=dict(include_usage=True))).encode()
    request = urllib.request.Request(LOCAL + "/v1/chat/completions", body,
                                     {"Content-Type": "application/json"})
    started = time.perf_counter()
    events = []
    token_ids = []
    usage = None
    with urllib.request.urlopen(request, timeout=300) as response:
        for raw in response:
            if not raw.startswith(b"data: ") or raw.strip().endswith(b"[DONE]"):
                continue
            obj = json.loads(raw[6:])
            if "error" in obj:
                raise RuntimeError(obj["error"])
            if obj.get("usage"):
                usage = obj["usage"]
            for choice in obj.get("choices", []):
                ids = choice.get("token_ids") or (choice.get("delta") or {}).get("token_ids") or []
                if ids:
                    events.append((time.perf_counter(), len(ids)))
                    token_ids.extend(ids)
    ended = time.perf_counter()
    if not usage or len(events) < 2 or len(token_ids) != usage["completion_tokens"]:
        raise RuntimeError("Decode smoke missing exact token-ID event accounting")
    results["decode"] = dict(completion_tokens=usage["completion_tokens"],
                              ttft_s=events[0][0] - started,
                              decode_tok_s=(len(token_ids) - events[0][1]) / (events[-1][0] - events[0][0]),
                              first_chunk_tokens=events[0][1], token_ids=token_ids,
                              protocol="A40 token-ID timing; exclude entire first speculative chunk")
    return results


def rollback():
    if DROPIN_LIVE.exists():
        DROPIN_LIVE.unlink()
    run(["systemctl", "--user", "daemon-reload"])
    run(["systemctl", "--user", "reset-failed", "dsv4-c2"])
    previous = service_state().get("InvocationID")
    run(["systemctl", "--user", "restart", "--no-block", "dsv4-c2"], check=False, timeout=120)
    wait_new_service(previous, seconds=1800)
    ok = health(LOCAL) and health(LAN) and len(workers.identities()) == 4
    info = model_info() if ok else {}
    return dict(rolled_back=True, health=ok, model=info.get("id"),
                max_model_len=info.get("max_model_len"),
                dropin_present=DROPIN_LIVE.exists())


def verify_rollback_readiness():
    """Static proof that removing the release drop-in restores sealed J36; no restart."""
    checks = {}
    checks["sealed_manifest"] = run(["sha256sum", "-c",
        "/opt/deepseek-v41/kernels/prod-j36-register/MANIFEST.sha256"]).returncode == 0
    checks["sealed_launcher_sha"] = sha("/opt/deepseek-v41/build-history/rocm10/phase-c2/serve_c2_j36_register.sh") == \
        "f2e1514b5d5da718392542a9899309ccd1938c2d84dd68e5c51a36f5ed57e537"
    base_dropins = {p.name: sha(p) for p in sorted(UNIT_DIR.glob("*.conf")) if p.name != DROPIN_LIVE.name}
    recorded = json.loads((ROOT / "ROLLBACK-J36.json").read_text())["dropins"]
    checks["base_dropins_unchanged"] = all(base_dropins.get(k) == v for k, v in recorded.items()
                                           if k != DROPIN_LIVE.name)
    cat = run(["systemctl", "--user", "cat", "dsv4-c2"]).stdout
    checks["j36_execstart_present"] = "serve_c2_j36_register.sh" in cat
    checks["release_dropin_is_overlay_only"] = "rm this file" in DROPIN_LIVE.read_text()
    checks["procedure"] = ["rm %s" % DROPIN_LIVE, "systemctl --user daemon-reload",
                            "systemctl --user reset-failed dsv4-c2",
                            "systemctl --user restart --no-block dsv4-c2",
                            "verify new service InvocationID active/running, LAN health200, model204800 and TP4"]
    checks["live_restoration_evidence"] = "register-a40 abort restored sealed J36 automatically (health 200, four workers)"
    checks["passed"] = all(v for k, v in checks.items() if isinstance(v, bool))
    return checks


def main():
    audit_path = KP / "audit.json"
    audit = json.loads(audit_path.read_text())
    if not audit.get("passed"):
        raise SystemExit("Qualification audit did not pass; refusing deployment")
    run(["sha256sum", "-c", str(ROOT / "MANIFEST.sha256")], timeout=120)
    if sha(DROPIN_STAGED) != json.loads((ROOT / "RELEASE.json").read_text())["dropin_sha256"]:
        raise SystemExit("Staged drop-in does not match the release record")
    idle()
    foreign = foreign_gpu_processes()
    if foreign:
        raise SystemExit("Foreign GPU processes present: " + json.dumps(foreign))

    rollback_manifest = dict(
        created_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        known_good="sealed J36 register release",
        service_unit=dict(path=str(Path("/opt/deepseek-v41/host/.config/systemd/user/dsv4-c2.service")),
                          sha256=sha("/opt/deepseek-v41/host/.config/systemd/user/dsv4-c2.service")),
        dropins={p.name: sha(p) for p in sorted(UNIT_DIR.glob("*.conf"))},
        sealed_launcher=dict(path="/opt/deepseek-v41/build-history/rocm10/phase-c2/serve_c2_j36_register.sh",
                             sha256=sha("/opt/deepseek-v41/build-history/rocm10/phase-c2/serve_c2_j36_register.sh")),
        sealed_manifest="/opt/deepseek-v41/kernels/prod-j36-register/MANIFEST.sha256",
        recovery=["rm %s" % DROPIN_LIVE, "systemctl --user daemon-reload",
                   "systemctl --user reset-failed dsv4-c2", "systemctl --user restart --no-block dsv4-c2"],
    )
    (ROOT / "ROLLBACK-J36.json").write_text(json.dumps(rollback_manifest, indent=2))

    report = dict(started_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                  qualification_audit_sha256=sha(audit_path),
                  release=json.loads((ROOT / "RELEASE.json").read_text()),
                  rollback_manifest=str(ROOT / "ROLLBACK-J36.json"),
                  pre_deploy=dict(foreign_gpu_processes=foreign, idle=True))
    try:
        previous = service_state().get("InvocationID")
        shutil.copyfile(DROPIN_STAGED, DROPIN_LIVE)
        run(["systemctl", "--user", "daemon-reload"])
        run(["systemctl", "--user", "reset-failed", "dsv4-c2"])
        run(["systemctl", "--user", "restart", "--no-block", "dsv4-c2"], timeout=120)
        report["new_service"] = wait_new_service(previous)
        report["verify"] = verify_deployment()
        (REPORT.parent / "worker-startup.json").write_text(json.dumps(report["verify"]["phase_a"], indent=2))
        REPORT.write_text(json.dumps(report, indent=2))
        report["activation"] = activation(report["verify"]["phase_a"])
        REPORT.write_text(json.dumps(report, indent=2))
        report["smoke"] = smoke()
        report["rollback_readiness"] = verify_rollback_readiness()
        if not report["rollback_readiness"]["passed"]:
            raise RuntimeError("Rollback readiness verification failed")
        time.sleep(20)
        if not health(LOCAL) or not health(LAN):
            raise RuntimeError("Service unstable after deployment")
        report["final_verify"] = verify_deployment()
        if report["final_verify"]["phase_a"]["identities"] != report["verify"]["phase_a"]["identities"]:
            raise RuntimeError("Production workers restarted during acceptance")
        report["post_wait_health"] = True
        report["deployed"] = True
    except Exception as exc:
        report["error"] = repr(exc)
        report["deployed"] = False
        try:
            report["rollback"] = rollback()
        finally:
            REPORT.write_text(json.dumps(report, indent=2))
        raise SystemExit("DEPLOY_FAILED_AND_ROLLED_BACK: " + repr(exc))
    REPORT.write_text(json.dumps(report, indent=2))
    print("DEPLOYED " + json.dumps(dict(verify=report["verify"], smoke=report["smoke"]), indent=2))


if __name__ == "__main__":
    main()
