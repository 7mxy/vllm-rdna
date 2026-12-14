"""One authorised retry setup: archive failure, configure private short IPC only."""
import hashlib
import json
from pathlib import Path
import shutil
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
KP = ROOT.parent
sys.path.insert(0,str(KP / "release"))
import deploy_k160 as d
import ipc_safety


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    assert not (ROOT / "retry-setup.json").exists(), "Exactly one additional retry setup"
    current = d.verify_deployment()
    assert current["lan_health"] and not d.foreign_gpu_processes()
    d.idle()
    for name in ("j46-profile.service","j46-recover.service"):
        assert d.run(["systemctl","--user","show",name,"-p","MainPID","--value"]).stdout.strip() == "0"
    assert json.loads((HERE / "attempt/state.json").read_text())["restoration_armed"] is False
    old_lines = (ROOT / "J46-INSTRUMENTATION.sha256").read_text().splitlines()
    pins = {name.strip():digest for digest,name in (line.split(None,1) for line in old_lines)}
    attention = {path:digest for path,digest in pins.items() if "runtime-site" in path}
    assert all(sha(path) == digest for path,digest in attention.items()), "Attention instrumentation changed"
    # Recover exact prior startup-helper bytes for forensic preservation, with
    # their original CPU-tested hashes as an independent check.
    prior = json.loads((ROOT / "pre-execution/instrumentation-validation.json").read_text())["source_sha256"]
    window = (HERE / "window.py").read_text().replace("import ipc_safety\n", "")
    start,end = window.index("def wait_runtime("),window.index("def run(auth_path):")
    window = window[:start]+window[end:]
    start = window.index('    command = json.loads((HERE / "runtime-command.json").read_text())\n')
    end = window.index('    verify_pins()\n',start)
    window = window[:start]+window[end:]
    start = window.index('    try:\n        ipc_cleanup = ')
    end = window.index('    atomic(ATTEMPT / "recovery.json"',start)
    window = window[:start]+window[end:]
    window = window.replace(',ipc_cleanup=ipc_cleanup','')
    window = window.replace('        wait_runtime(server)\n        atomic(ATTEMPT / "ipc-live-sockets.json",ipc_safety.inspect_live(command["env"]))\n',
        '        if not d.wait_health("http://127.0.0.1:18321", 600):\n            raise RuntimeError("Isolated diagnostic runtime readiness timeout")\n')
    launch = (HERE / "launch_runtime.py").read_text().replace("import ipc_safety\n", "")
    launch = launch.replace('    ipc_safety.ownership(env)\n    for value in ipc_safety.generated_paths(env["VLLM_RPC_BASE_PATH"])[0].values():\n        ipc_safety.byte_check(value)\n','')
    for name,source in (("window.py",window),("launch_runtime.py",launch)):
        assert hashlib.sha256(source.encode()).hexdigest() == prior[str(HERE/name)], "Prior helper reconstruction mismatch: "+name
    archive = ROOT / "attempt-01-records"
    archive.mkdir()
    for name in ("J46-REPORT.md","J46-EVIDENCE.sha256","J46-INSTRUMENTATION.sha256","execution-result.json",
                 "attention-stage-timing.json","csr-coverage.json","instrumentation-validation.json","production-health.json",
                 "MAINTENANCE-AUTHORISED.json","window.log","recovery.log"):
        shutil.copyfile(ROOT / name,archive / name)
    shutil.copyfile(HERE / "runtime-command.json",archive / "runtime-command.json")
    (archive / "window.py").write_text(window)
    (archive / "launch_runtime.py").write_text(launch)
    (HERE / "attempt").rename(archive / "attempt")
    private,nonce = ipc_safety.create_private()
    command = json.loads((HERE / "runtime-command.json").read_text())
    changes = {key:str(private) for key in ("TMPDIR","TMP","TEMP","VLLM_RPC_BASE_PATH")}
    changes.update(J46_IPC_NONCE=nonce,KP_A2A_KEY="j46-authorised-retry-02")
    command["env"].update(changes)
    (HERE / "runtime-command.json").write_text(json.dumps(command,indent=2))
    proof = ipc_safety.preflight(command)
    (ROOT / "retry-ipc-preflight.json").write_text(json.dumps(proof,indent=2))
    auth = dict(authorised_by_user=True,scope="J46_DIAGNOSTIC_ONLY",
        user_instruction_reference="Explicit user2026-11-17T18:40:42Z: J46 Retry — Fix ZeroMQ IPC Path and Complete Profiling; one additional bounded attempt, no further approval, unchanged numerical runtime/instrumentation/workload",
        window_start_utc="2026-11-17T18:40:42+00:00",window_end_utc="2026-11-17T20:30:00+00:00",
        attempts_authorised=1,attempt="retry-02",maximum_profile_runtime_seconds=2100,
        maximum_cleanup_seconds=90,maximum_independent_recovery_seconds=1800)
    (ROOT / "MAINTENANCE-AUTHORISED.json").write_text(json.dumps(auth,indent=2))
    files = [Path(path) for path in pins]
    files += [HERE/name for name in ("ipc_safety.py","test_ipc.py","configure_retry.py")]
    (ROOT / "J46-INSTRUMENTATION.sha256").write_text("".join(f"{sha(p)}  {p}\n" for p in sorted(set(files))))
    record = dict(status="RETRY_CONFIGURED_NOT_STARTED",archive=str(archive),
        ipc_preflight=proof,changes=changes,unchanged_attention_source_sha256=attention,
        old_helpers_reconstructed_and_hash_verified=True,
        production_before=d.service_state(),production_configuration_changed=False,
        original_warmup_and_profile_workload_unchanged=True)
    (ROOT / "retry-setup.json").write_text(json.dumps(record,indent=2))
    print(json.dumps(dict(status=record["status"],private_directory=str(private),
                         max_actual_socket_bytes=proof["max_actual_path_bytes"],limit=proof["platform_limit_bytes"])))


if __name__ == "__main__":
    main()
