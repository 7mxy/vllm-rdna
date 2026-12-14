"""CPU-only startup/execution acceptance bound to current service workers.

Startup proves installation, configuration and existing selections, not M126.
Execution additionally requires fresh per-shape increments after a successful
request. No arithmetic or plugin behaviour is changed here.
"""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

LIB_SHA = "0037d6c2c88b8f17ad75de79dcf66c04c8b6d74276f0300d7ba4d6992352a418"
POLICY_SHA = "3fdf7cc14415bd6b7c95b620f82d0142c010782e756730118603e128c24f5ba6"
RELEASE = "k160-dense2d-0.1.0rc1"
M126 = {"126x512x4096", "126x1024x8192", "126x2048x4096",
        "126x4096x1024", "126x4096x1536", "126x12288x4096"}
FLAGS = {"DSV4_K160_DENSE2D": "1", "DSV4_KP_MM_REGISTER": "1", "SPT_NOENV": "1",
         **{k: "0" for k in ("DSV4_KP_DENSE_2D", "DSV4_HC_HEAD_DETERMINISTIC",
             "DSV4_KP_POST_CAPTURE_EMPTY_CACHE", "DSV4_KP_PROFILE16", "DSV4_KP_LEDGER16",
             "DSV4_KP_CENSUS16", "DSV4_LP_OBSERVER")}}
CONFIG = dict(tp=4, max_model_len=204800, max_num_seqs=4,
              max_num_batched_tokens=512, speculative_tokens=3, kv_cache_memory_bytes=3000000000)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def policy_keys():
    root = Path(__file__).resolve().parent / "site/dsv4_k160_dense2d/assets"
    policy = (root / "policy.json").read_bytes()
    require(hashlib.sha256(policy).hexdigest() == POLICY_SHA, "Policy hash mismatch")
    require(hashlib.sha256((root / "kp_dense_2d.so").read_bytes()).hexdigest() == LIB_SHA,
            "Library hash mismatch")
    record = json.loads(policy)
    keys = set(record["selected"])
    require(len(keys) == 24 and M126 <= keys and record["library_sha256"] == LIB_SHA,
            "Expected exact pinned 24-shape policy")
    return keys


def identities():
    """Return exactly the TP workers in the current production service cgroup."""
    group = subprocess.check_output(["systemctl", "--user", "show", "dsv4-c2",
                                     "-p", "ControlGroup", "--value"], text=True, timeout=10).strip()
    require(bool(group), "No production service cgroup")
    btime = next(int(line.split()[1]) for line in Path("/proc/stat").read_text().splitlines()
                 if line.startswith("btime "))
    hz = os.sysconf("SC_CLK_TCK")
    result = {}
    for proc in Path("/proc").iterdir():
        if not proc.name.isdigit():
            continue
        try:
            command = (proc / "cmdline").read_bytes().split(b"\0")[0].decode()
            if not command.startswith("VLLM::Worker_TP"):
                continue
            groups = (proc / "cgroup").read_text().splitlines()
            if not any(line == "0::" + group or line.startswith("0::" + group + "/") for line in groups):
                continue
            ticks = int((proc / "stat").read_text().rsplit(")", 1)[1].split()[19])
            result[proc.name] = dict(pid=int(proc.name), title=command,
                                     start_ticks=ticks, born=btime + ticks / hz)
        except (OSError, ValueError, IndexError):
            continue
    require(len(result) == 4, "Expected four live TP workers")
    require({row["title"] for row in result.values()} ==
            {f"VLLM::Worker_TP{i}_EP{i}" for i in range(4)}, "Unexpected TP identities")
    return result


def snapshot(directory, live):
    directory = Path(directory)
    files = set(directory.glob("k160-dense2d-worker-*.json"))
    expected = {directory / f"k160-dense2d-worker-{pid}.json" for pid in live}
    require(files == expected, "Missing, extra or stale worker proof files")
    result = dict(captured_at=time.time(), identities=live, workers={}, runtime={}, mtimes={})
    for pid in live:
        worker = directory / f"k160-dense2d-worker-{pid}.json"
        runtime = directory / f"k160-runtime-{pid}-after-capture.json"
        result["workers"][pid] = json.loads(worker.read_text())
        result["runtime"][pid] = json.loads(runtime.read_text())
        result["mtimes"][pid] = dict(worker=worker.stat().st_mtime, runtime=runtime.stat().st_mtime)
    return result


def validate(bundle, keys, baseline=None, workload=None):
    ids, workers, runtime = (bundle[k] for k in ("identities", "workers", "runtime"))
    require(len(ids) == 4 and set(ids) == set(workers) == set(runtime), "Missing worker identity")
    for pid, identity in ids.items():
        row, rt = workers[pid], runtime[pid]
        require(rt.get("pid") == identity["pid"] == int(pid), "Stale runtime PID")
        require(bundle["mtimes"][pid]["worker"] >= identity["born"] and
                bundle["mtimes"][pid]["runtime"] >= identity["born"], "Proof predates live worker")
        require(row.get("sha256") == LIB_SHA and row.get("policy_sha256") == POLICY_SHA,
                "Worker asset hash mismatch")
        for record in (row, rt):
            require(record.get("release_id") == RELEASE and record.get("loader") == "vllm.general_plugins",
                    "Incorrect plugin identity")
            require(record.get("runtime_flags") == FLAGS, "Missing or unexpected worker flags")
        require(rt.get("phase") == "after-capture" and rt.get("configuration") == CONFIG and
                rt.get("deterministic_algorithms") is False, "Worker runtime configuration mismatch")
        require(row.get("mismatches") == 0 and row.get("checked", 0) > 0, "Worker self-check failed")
        counts = row.get("counts", {})
        require(counts and set(counts) <= keys and all(type(v) is int and v > 0 for v in counts.values()),
                "Unexpected selected shape/count (fallback contract)")
        require(row.get("selected", 0) == sum(counts.values()), "Selection counter mismatch")
        require(type(row.get("fallbacks")) is int and row["fallbacks"] >= 0, "Invalid fallback diagnostics")
    if baseline is not None:
        require(workload is not None and workload.get("returncode") == 0 and
                workload.get("timed_out") is False and workload.get("completed") is True,
                "Activation workload failed or timed out")
        require(ids == baseline["identities"], "Workers replaced during activation workload")
        require(baseline["captured_at"] <= workload["started"] < workload["finished"] <= bundle["captured_at"],
                "Invalid workload/proof chronology")
        for pid, row in workers.items():
            require(bundle["mtimes"][pid]["worker"] >= workload["started"], "Proof predates required workload")
            previous = baseline["workers"][pid].get("counts", {})
            require(all(row["counts"].get(k, 0) > previous.get(k, 0) for k in M126),
                    "Missing fresh execution of all six M126 shapes")
    return bundle


def check(directory, expected=4, wait_s=0, baseline=None, workload=None):
    require(expected == 4, "Production requires exactly four workers")
    keys = policy_keys()
    deadline = time.monotonic() + wait_s
    while True:
        try:
            return validate(snapshot(directory, identities()), keys, baseline, workload)
        except (OSError, ValueError) as exc:
            if time.monotonic() >= deadline:
                raise ValueError("Worker acceptance failed: " + str(exc)) from exc
        time.sleep(2)


if __name__ == "__main__":
    directory = sys.argv[1]
    expected = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    wait_s = int(sys.argv[3]) if len(sys.argv) > 3 else 0
    bundle = check(directory, expected, wait_s)
    print("STARTUP_WORKERS_OK " + json.dumps(bundle))
