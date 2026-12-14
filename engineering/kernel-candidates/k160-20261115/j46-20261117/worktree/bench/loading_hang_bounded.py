"""Run the unchanged validated launcher with a hard deadline and owned cleanup."""
import os
import json
import math
from pathlib import Path
import signal
import subprocess
import time

import psutil

launcher = "/opt/deepseek-v41/host/w4a8_runs/dsv4-k160-bf16-trace/prefetch8-defaulton-validate-20261022T075250Z/serve.sh"
out = Path(os.environ["LOAD_DIAG_OUT"])
env = dict(os.environ, LOG=str(out / "serve.log"))
owned = {}
proc = subprocess.Popen(["bash", launcher], env=env, start_new_session=True)
deadline = time.monotonic() + 210
try:
    while time.monotonic() < deadline and proc.poll() is None:
        for child in psutil.Process().children(recursive=True):
            owned[child.pid] = child
        log = out / "serve.log"
        if log.exists() and "Application startup complete" in log.read_text(errors="replace"):
            print("STARTUP_PASS", flush=True)
            choices = []
            for repeat in range(2):
                result = subprocess.run([
                    "curl", "--fail", "--max-time", "45", "-sS",
                    "http://127.0.0.1:18320/v1/completions",
                    "-H", "Content-Type: application/json", "-d",
                    '{"model":"dsv4-flash","prompt":"The capital of France is","max_tokens":16,"temperature":0,"logprobs":5}'
                ], capture_output=True, text=True, timeout=50)
                (out / f"completion-{repeat}.json").write_text(result.stdout)
                assert result.returncode == 0, result.stderr
                choice = json.loads(result.stdout)["choices"][0]
                values = choice["logprobs"]["token_logprobs"]
                assert values and all(v is not None and math.isfinite(v) for v in values)
                assert all(math.isfinite(v) for item in choice["logprobs"]["top_logprobs"] for v in item.values())
                choices.append(choice)
                print("COMPLETION", repeat, choice["text"], flush=True)
            assert choices[0]["text"] == choices[1]["text"]
            assert choices[0]["logprobs"] == choices[1]["logprobs"]
            print("FINITE_LOGPROBS_AND_EXACT_REPEAT_PASS", flush=True)
            break
        time.sleep(2)
    else:
        print("STARTUP_TIMEOUT_OR_EXIT", proc.poll(), flush=True)
finally:
    # psutil Process objects verify creation times, protecting against PID reuse.
    for child in psutil.Process().children(recursive=True):
        owned[child.pid] = child
    for child in reversed(list(owned.values())):
        try:
            child.send_signal(signal.SIGTERM)
        except psutil.NoSuchProcess:
            pass
    _, alive = psutil.wait_procs(list(owned.values()), timeout=8)
    for child in alive:
        try:
            child.kill()
        except psutil.NoSuchProcess:
            pass
    psutil.wait_procs(alive, timeout=5)
    print("OWNED_CLEANUP_DONE", flush=True)
