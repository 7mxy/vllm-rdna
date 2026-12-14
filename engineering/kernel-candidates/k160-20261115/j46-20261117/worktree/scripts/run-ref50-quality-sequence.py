"""Recover/complete unchanged qualification gates with explicit outcome metadata."""

import argparse
import datetime
import hashlib
import json
import re
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import torch


def utc():
    return datetime.datetime.now(datetime.UTC).isoformat()


def digest(path):
    result = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(8 * 1024**2), b""):
            result.update(block)
    return result.hexdigest()


def save(path, value):
    with path.open("x") as output:
        json.dump(value, output, indent=2)


def classify(capture, transcript, returncode, timed_out=False):
    records, parse_errors = [], []
    if capture.exists():
        for number, line in enumerate(capture.read_text(errors="replace").splitlines(), 1):
            try:
                records.append(json.loads(line))
            except ValueError as exc:
                parse_errors.append({"line": number, "error": repr(exc)})
    text = transcript.read_text() if transcript.exists() else ""
    responses = [r for r in records if r.get("kind") == "response"]
    errors = [r for r in records if r.get("kind") == "request-error"]
    result = re.search(r"RESULT (PASS|FAIL):.*", text)
    duration = re.search(r"\(([0-9.]+)s;", result[0]) if result else None
    complete = bool(records and records[-1].get("kind") == "run-completed")
    status = "TIMEOUT" if timed_out else "INCONCLUSIVE"
    if not timed_out and complete and len(responses) == 48 and not errors and not parse_errors and result:
        expected_code = 0 if result[1] == "PASS" else 1
        if returncode == expected_code:
            status = result[1]
    return {
        "status": status, "returncode": returncode, "external_timeout": timed_out,
        "comparator_completed": complete, "response_count": len(responses),
        "request_errors": errors, "gate_result": result[0] if result else None,
        "capture_parse_errors": parse_errors,
        "gate_reported_wall_seconds": float(duration[1]) if duration else None,
        "captured_request_span_seconds": (
            max(r["ended_monotonic"] for r in responses) - min(r["started_monotonic"] for r in responses)
            if responses else None
        ),
        "capture_sha256": digest(capture) if capture.exists() else None,
        "transcript_sha256": digest(transcript) if transcript.exists() else None,
    }


def memory_snapshot():
    result = subprocess.run(["rocm-smi", "--showuse", "--showmeminfo", "vram"],
                            capture_output=True, text=True, timeout=30)
    return {"utc": utc(), "returncode": result.returncode, "text": result.stdout,
            "scope": "Point-in-time device usage; not transient peak allocation"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--runs", default="2,3")
    parser.add_argument("--base-url", default="http://127.0.0.1:18320")
    parser.add_argument("--model", default="dsv4-flash")
    parser.add_argument("--run-timeout", type=int, default=1200)
    parser.add_argument("--recover-only", action="store_true")
    args = parser.parse_args()
    runs = [int(value) for value in args.runs.split(",")]
    if runs != [2, 3] or args.run_timeout != 1200:
        parser.error("This predeclared controller only runs 2,3 with a 1200s external guard")
    repo = Path(__file__).resolve().parents[1]
    tree = Path("/opt/deepseek-v41/archive/framework-src/vllm-rdna-v031")
    if args.recover_only:
        capture = args.run_dir / "concurrency-repeat1.jsonl"
        transcript = args.run_dir / "concurrency-repeat1.txt"
        result = classify(capture, transcript, 1)
        result.update({"recorded_at_utc": utc(),
                       "completion_file_mtime_utc": datetime.datetime.fromtimestamp(capture.stat().st_mtime, datetime.UTC).isoformat(),
                       "utc_scope": "Filesystem completion timestamp; original absolute launch UTC not recorded",
                       "gpu_snapshot_scope": "Recovery-time snapshot, not run1 peak",
                       "gpu": memory_snapshot()})
        save(args.run_dir / "qualification-run1-recovery.json", result)
        print(json.dumps(result), flush=True)
        return
    outcomes = {}
    for number in runs:
        for suffix in ("jsonl", "txt"):
            if (args.run_dir / f"concurrency-repeat{number}.{suffix}").exists():
                raise FileExistsError("Refusing to repeat/overwrite an existing qualification run")
    identity_path = args.run_dir / "qualification-identity.json"
    if identity_path.exists():
        raise FileExistsError("Identity already exists; inspect evidence before restarting controller")
    config = args.model_dir / "config.json"
    index = args.model_dir / "model.safetensors.index.json"
    names = sorted(set(json.loads(index.read_text())["weight_map"].values()))
    shards = []
    print("Hashing indexed on-disk model shards once; excluded from gate wall time", flush=True)
    for number, name in enumerate(names, 1):
        if re.fullmatch(r"model-\d{5}-of-\d{5}\.safetensors", name) is None:
            raise ValueError("Unexpected indexed shard name")
        path = args.model_dir / name
        before = path.stat()
        checksum = digest(path)
        after = path.stat()
        if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            raise RuntimeError("Checkpoint changed during hashing")
        shards.append({"file": name, "size": after.st_size, "mtime_ns": after.st_mtime_ns, "sha256": checksum})
        if number % 8 == 0 or number == len(names):
            print(f"Model identity: {number}/{len(names)} shards hashed", flush=True)
    source_head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=tree, text=True).strip()
    diff_sha = hashlib.sha256(subprocess.check_output(["git", "diff", "--binary"], cwd=tree)).hexdigest()
    extension_sha = digest(tree / "vllm/_rocm_C.abi3.so")
    if (source_head != "d33756ce378b7da27708feae75c207fdb28755c0"
            or diff_sha != "81c04d81ef9b2ec280bcf547240e66ca21548e6ec2f16d51b05ac8f33bf6062e"
            or extension_sha != "112f1a03c63a459694418d2251d85554b91300680d35cdab7a4b9cee04801041"):
        raise RuntimeError("Protected implementation identity changed")
    identity = {"collected_at_utc": utc(), "source_head": source_head, "source_diff_sha256": diff_sha,
                "extension_sha256": extension_sha,
                "kernel_source_sha256": digest(tree / "csrc/rocm/rdna/dsv4/mhc.cu"),
                "projection_source_sha256": digest(tree / "vllm/models/deepseek_v4/amd/rdna/ops.py"),
                "launcher_sha256": digest(args.run_dir / "serve.sh"),
                "startup_probe_sha256": digest(args.run_dir / "probe/sitecustomize.py"),
                "capture_driver_sha256": digest(repo / "scripts/capture-ref50-concurrency.py"),
                "gate_source_sha256": digest(tree / "tools/rdna/port_v031/concurrency_probe.py"),
                "controller_sha256": digest(Path(__file__).resolve()),
                "torch": torch.__version__, "torch_git": torch.version.git_version, "hip_build": torch.version.hip,
                "model_config_sha256": digest(config), "model_index_sha256": digest(index), "shards": shards,
                "tokenizer_sha256": digest(args.model_dir / "tokenizer.json"),
                "server_launch_provenance": json.loads((args.run_dir / "provenance.json").read_text()),
                "runtime_plan": json.loads((args.run_dir / "run-plan.json").read_text()),
                "worker_environment_probe": (args.run_dir / "moe-flag-probe.txt").read_text(),
                "scope": "On-disk checkpoint content; not a hash of transformed GPU-resident weights or every loaded library"}
    identity["model_content_id"] = hashlib.sha256(json.dumps({
        "config": identity["model_config_sha256"], "index": identity["model_index_sha256"],
        "shards": [{k: value[k] for k in ("file", "size", "sha256")} for value in shards],
    }, sort_keys=True).encode()).hexdigest()
    save(identity_path, identity)
    for number in runs:
        with urllib.request.urlopen(args.base_url + "/health", timeout=15) as health:
            if health.status != 200:
                raise RuntimeError("Candidate unhealthy; stop sequence")
        for value in shards:
            stat = (args.model_dir / value["file"]).stat()
            if (stat.st_size, stat.st_mtime_ns) != (value["size"], value["mtime_ns"]):
                raise RuntimeError("Model changed since identity capture")
        capture = args.run_dir / f"concurrency-repeat{number}.jsonl"
        transcript = args.run_dir / f"concurrency-repeat{number}.txt"
        command = [sys.executable, str(repo / "scripts/capture-ref50-concurrency.py"),
                   "--capture", str(capture), "--url", args.base_url + "/v1/completions", "--model", args.model]
        before_gpu = memory_snapshot()
        record = {"run": number, "command": command, "identity_sha256": digest(identity_path),
                  "started_utc": utc(), "gpu_before": before_gpu}
        start = time.monotonic()
        timed_out = False
        print(f"Starting predeclared concurrency run {number}", flush=True)
        with transcript.open("x") as output:
            try:
                process = subprocess.run(command, cwd=repo, stdout=output, stderr=subprocess.STDOUT,
                                         timeout=args.run_timeout)
                returncode = process.returncode
            except subprocess.TimeoutExpired:
                timed_out, returncode = True, None
        record.update({"ended_utc": utc(), "wall_seconds": time.monotonic() - start,
                       "gpu_after": memory_snapshot(), **classify(capture, transcript, returncode, timed_out)})
        save(args.run_dir / f"qualification-run{number}.json", record)
        outcomes[str(number)] = record["status"]
        print(json.dumps({k: record[k] for k in ("run", "status", "wall_seconds", "gate_result")}), flush=True)
        if record["status"] not in ("PASS", "FAIL"):
            for remaining in runs:
                outcomes.setdefault(str(remaining), "NOT TESTED")
            save(args.run_dir / "qualification-sequence-summary.json",
                 {"runs": outcomes, "status": "INCONCLUSIVE", "reason": "Infrastructure/timeout interruption"})
            print("Stopping sequence for TIMEOUT/INCONCLUSIVE infrastructure result; remaining run NOT TESTED", flush=True)
            return 2
    recovery = args.run_dir / "qualification-run1-recovery.json"
    if recovery.exists():
        outcomes["1"] = json.loads(recovery.read_text())["status"]
    status = "PASS" if len(outcomes) == 3 and all(value == "PASS" for value in outcomes.values()) else "FAIL"
    save(args.run_dir / "qualification-sequence-summary.json", {"runs": outcomes, "status": status})
    return 0 if status == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
