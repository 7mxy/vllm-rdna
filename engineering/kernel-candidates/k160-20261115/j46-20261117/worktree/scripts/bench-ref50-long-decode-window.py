"""Separate 59K prefill/decode interference from overlapping steady decode.

Closes both streams after a bounded decode-only sample. This is a performance
diagnostic, not the unchanged exact-key correctness gate or a full-wave bench.
"""

import argparse
import importlib.util
import json
import socket
import threading
import time
import urllib.request
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:18320")
    parser.add_argument("--model", default="dsv4-flash")
    parser.add_argument("--target-tokens", type=int, default=59000)
    parser.add_argument("--sample-tokens", type=int, default=32)
    parser.add_argument("--warmup-tokens", type=int, default=8)
    parser.add_argument("--profile-phase", choices=("none", "prefill", "decode"), default="none")
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.sample_tokens < 2 or args.warmup_tokens < 1:
        parser.error("need absent output and sample-tokens >= 2")
    source = Path(__file__).with_name("bench-vllm-ref36-long-concurrency.py")
    spec = importlib.util.spec_from_file_location("ref50_long_gate", source)
    gate = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gate)
    records = gate.size_records(args.base_url, args.model, args.target_tokens)
    prompts = [gate.make_prompt(records, gate.KEYS[i], gate.POSITIONS[i])
               for i in (0, 1)]
    counts = [gate.token_count(args.base_url, args.model, prompt) for prompt in prompts]
    if max(counts) + args.max_tokens > 65536:
        parser.error("prompt plus output budget exceeds Ref50 maxlen")
    condition = threading.Condition()
    stop = threading.Event()
    sockets = [None, None]
    states = [{"events": [], "tokens": 0, "error": None, "finished": False}
              for _ in prompts]
    started = time.monotonic()

    def worker(index):
        request = urllib.request.Request(
            args.base_url + "/v1/completions",
            json.dumps({
                "model": args.model, "prompt": prompts[index], "stream": True,
                "max_tokens": args.max_tokens, "temperature": 0,
                "ignore_eos": True, "logprobs": 0,
                "return_tokens_as_token_ids": True,
            }).encode(), {"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(request, timeout=1800) as response:
                with condition:
                    sockets[index] = response.fp.raw._sock
                for raw in response:
                    if stop.is_set():
                        break
                    if not raw.startswith(b"data: "):
                        continue
                    data = raw[6:].strip()
                    if data == b"[DONE]":
                        break
                    item = json.loads(data)
                    if item.get("error"):
                        raise RuntimeError(item["error"])
                    choices = item.get("choices", [])
                    if not choices:
                        continue
                    choice = choices[0]
                    tokens = (choice.get("logprobs") or {}).get("tokens") or []
                    if not tokens:
                        continue
                    with condition:
                        states[index]["tokens"] += len(tokens)
                        states[index]["events"].append({
                            "seconds": time.monotonic() - started,
                            "count": states[index]["tokens"], "tokens": tokens,
                            "text": choice.get("text", ""),
                        })
                        condition.notify_all()
        except Exception as exc:  # noqa: BLE001 - propagate thread errors to coordinator
            with condition:
                if not stop.is_set():
                    states[index]["error"] = repr(exc)
                condition.notify_all()
        finally:
            with condition:
                states[index]["finished"] = True
                condition.notify_all()

    # Reserve output before sending expensive generation requests.
    with args.output.open("x") as output:
        def profile(action):
            request = urllib.request.Request(args.base_url + "/" + action + "_profile", data=b"", method="POST")
            with urllib.request.urlopen(request, timeout=120) as response:
                if response.status != 200:
                    raise RuntimeError("Profiler API did not acknowledge request")

        if args.profile_phase == "prefill":
            profile("start")
        threads = [threading.Thread(target=worker, args=(i,)) for i in (0, 1)]
        for thread in threads:
            thread.start()
        window_start = None
        initial = None
        complete = False
        try:
            with condition:
                ready = condition.wait_for(
                    lambda: all(s["tokens"] >= args.warmup_tokens for s in states)
                    or any(s["error"] or s["finished"] for s in states), timeout=1800,
                )
                if not ready or any(s["error"] or s["finished"] for s in states):
                    raise RuntimeError("Both streams did not remain live until decode overlap")
            if args.profile_phase == "decode":
                profile("start")
            with condition:
                window_start = time.monotonic() - started
                initial = [s["tokens"] for s in states]
                sampled = condition.wait_for(
                    lambda: all(s["tokens"] >= n + args.sample_tokens
                                for s, n in zip(states, initial, strict=True))
                    or any(s["error"] or s["finished"] for s in states), timeout=300,
                )
                if not sampled or any(s["error"] or s["finished"] for s in states):
                    raise RuntimeError("Decode sample incomplete")
                complete = True
        finally:
            stop.set()
            for sock in sockets:
                if sock is not None:
                    try:
                        sock.shutdown(socket.SHUT_RDWR)
                    except OSError:
                        pass  # Stream already closed by its worker.
            for thread in threads:
                thread.join()
            profile_stop_error = None
            if args.profile_phase != "none":
                try:
                    profile("stop")
                except (OSError, RuntimeError) as exc:
                    profile_stop_error = repr(exc)
            artifact = {
                "target_tokens": args.target_tokens, "prompt_tokens": counts,
                "max_tokens": args.max_tokens, "sample_tokens": args.sample_tokens,
                "window_start_seconds": window_start, "initial_counts": initial,
                "diagnostic_complete": complete,
                "warmup_tokens": args.warmup_tokens,
                "profile_phase": args.profile_phase,
                "profile_stop_error": profile_stop_error,
                "states": states,
                "note": "Streams deliberately cancelled after sampling; logprobs=0",
            }
            if complete:
                end = max(s["events"][-1]["seconds"] for s in states)
                elapsed = end - window_start
                generated = [s["tokens"] - n for s, n in zip(states, initial, strict=True)]
                artifact["window_seconds"] = elapsed
                artifact["window_generated_tokens"] = generated
                artifact["aggregate_window_tokens_per_second"] = sum(generated) / elapsed
                artifact["request_window_tokens_per_second"] = [n / elapsed for n in generated]
            output.write(json.dumps(artifact, indent=2) + "\n")
            output.flush()
        print(json.dumps({k: v for k, v in artifact.items() if k != "states"}, indent=2))


if __name__ == "__main__":
    main()
