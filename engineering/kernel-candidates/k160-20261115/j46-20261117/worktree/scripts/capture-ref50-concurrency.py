"""Run the unchanged concurrency gate while retaining its parsed responses."""

import argparse
import hashlib
import importlib.util
import json
import sys
import threading
import time
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__, add_help=False)
    parser.add_argument("--capture", type=Path, required=True)
    args, probe_args = parser.parse_known_args()
    source = Path(
        "/opt/deepseek-v41/archive/framework-src/vllm-rdna-v031/"
        "tools/rdna/port_v031/concurrency_probe.py"
    )
    spec = importlib.util.spec_from_file_location("ref50_concurrency_probe", source)
    probe = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(probe)
    original = probe.complete
    lock = threading.Lock()
    with args.capture.open("x") as output:
        output.write(json.dumps({
            "kind": "provenance", "probe": str(source),
            "probe_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
            "args": probe_args,
            "note": "Parsed probe responses and request errors, not HTTP wire captures",
        }) + "\n")
        output.flush()

        def capture(url, model, prompt, max_tokens):
            started = time.monotonic()
            record = {
                "started_monotonic": started, "prompt": prompt,
                "max_tokens": max_tokens,
            }
            try:
                result = original(url, model, prompt, max_tokens)
                record.update(kind="response", result=result)
            except Exception as exc:
                record.update(kind="request-error", error=repr(exc))
                raise
            finally:
                record["ended_monotonic"] = time.monotonic()
                with lock:
                    output.write(json.dumps(record) + "\n")
                    output.flush()
            return result

        probe.complete = capture
        sys.argv = [str(source), *probe_args]
        try:
            status = probe.main()
        except BaseException as exc:
            output.write(json.dumps({
                "kind": "run-aborted", "error": repr(exc),
            }) + "\n")
            output.flush()
            raise
        output.write(json.dumps({"kind": "run-completed", "exit_code": status}) + "\n")
        output.flush()
        return status


if __name__ == "__main__":
    raise SystemExit(main())
