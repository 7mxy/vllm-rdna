"""Bounded cold-prefill API probes; no GPU contexts or server mutations."""
import hashlib
import json
from pathlib import Path
import random
import sys
import time
import urllib.request

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:18320"
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(__file__).parent
LABEL = sys.argv[3] if len(sys.argv) > 3 else "J35"
if len(sys.argv) > 2:
    OUT.mkdir(exist_ok=False)


def post(path, body, timeout=60):
    req = urllib.request.Request(
        BASE + path, json.dumps(body).encode(), {"Content-Type": "application/json"}
    )
    return urllib.request.urlopen(req, timeout=timeout)


def metrics():
    with urllib.request.urlopen(BASE + "/metrics", timeout=10) as response:
        return response.read().decode()


for size in (8192, 32768, 59000, 131072, 200000):
    output = OUT / f"{LABEL.lower()}-prefill-{size}.json"
    if output.exists():
        raise FileExistsError(output)
    rng = random.Random(20261115 + size)
    words = ["ledger", "harbor", "signal", "copper", "meadow", "vector",
             "orbit", "lantern", "quartz", "river", "module", "anchor"]
    text = f"K160 qualification size {size}. " + " ".join(
        rng.choice(words) for _ in range(size)
    )
    with post("/tokenize", {"model": "dsv4-flash", "prompt": text}) as response:
        ids = json.load(response)["tokens"]
    if len(ids) < size:
        raise RuntimeError("Insufficient prompt tokens")
    ids = ids[:size]
    before = metrics()
    # Never queue a long test behind another user's production request.
    import re
    for name in ("num_requests_running", "num_requests_waiting"):
        values = re.findall(r"^vllm:" + name + r"\{[^}]*\} ([0-9.e+]+)$", before, re.M)
        if not values or any(float(value) != 0 for value in values):
            raise RuntimeError("Production scheduler is not idle: " + name)
    started = time.perf_counter()
    first = None
    usage = None
    texts = []
    with post("/v1/completions", {
        "model": "dsv4-flash", "prompt": ids, "max_tokens": 8,
        "temperature": 0, "seed": 0, "stream": True,
        "stream_options": {"include_usage": True},
    }, timeout=1200) as response:
        for raw in response:
            if time.perf_counter() - started > 1200:
                raise TimeoutError("Prefill wall budget exceeded")
            if not raw.startswith(b"data: ") or b"[DONE]" in raw:
                continue
            obj = json.loads(raw[6:])
            if "error" in obj:
                raise RuntimeError(obj["error"])
            usage = obj.get("usage") or usage
            for choice in obj.get("choices", []):
                fragment = choice.get("text") or ""
                if fragment and first is None:
                    first = time.perf_counter()
                texts.append(fragment)
    ended = time.perf_counter()
    if first is None or usage is None or usage["prompt_tokens"] != size:
        raise RuntimeError("Missing first generated token or inconsistent usage")
    result = dict(
        production=LABEL, base=BASE, prompt_tokens=size,
        prompt_ids_sha256=hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
        ttft_s=first-started, total_s=ended-started,
        prefill_tok_s=size/(first-started), usage=usage,
        output="".join(texts), metrics_before=before, metrics_after=metrics(),
        protocol="deterministic length-specific random prompt; exact token count; "
                 "prefix cache enabled; TTFT starts at first nonempty text; max_tokens=8",
    )
    with output.open("x") as stream:
        json.dump(result, stream, indent=2)
    print(json.dumps({key: result[key] for key in (
        "production", "prompt_tokens", "ttft_s", "total_s", "prefill_tok_s", "usage"
    )}), flush=True)
