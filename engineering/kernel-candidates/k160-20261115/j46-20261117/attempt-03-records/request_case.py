"""Future authorised-window client: qualified payload, strict output comparison."""
import hashlib
import json
import random
import struct
import time
import urllib.request

BASE = "http://127.0.0.1:18321"


def post(path, body=None, timeout=800):
    return urllib.request.urlopen(urllib.request.Request(BASE+path,
        json.dumps(body or {}).encode(), {"Content-Type":"application/json"}), timeout=timeout)


def prompt(size):
    rng = random.Random(20261115+size)
    words = ["ledger","harbor","signal","copper","meadow","vector","orbit","lantern","quartz","river","module","anchor"]
    text = f"K160 qualification size {size}. " + " ".join(rng.choice(words) for _ in range(size))
    with post("/tokenize", dict(model="dsv4-flash", prompt=text)) as response:
        ids = json.load(response)["tokens"]
    if len(ids) < size:
        raise RuntimeError("Insufficient tokenized input")
    return ids[:size]


def request(ids):
    with post("/reset_prefix_cache") as response:
        if response.status != 200 or json.load(response).get("success") is not True:
            raise RuntimeError("Cold-cache reset failed")
    start, first = time.perf_counter(), None
    tokens, logprobs, text, usage = [], [], [], None
    with post("/v1/completions", dict(model="dsv4-flash", prompt=ids, max_tokens=8,
        temperature=0, seed=0, stream=True, return_token_ids=True, logprobs=5,
        stream_options=dict(include_usage=True))) as response:
        for raw in response:
            if time.perf_counter()-start > 800:
                raise TimeoutError("Client wall budget exceeded")
            if not raw.startswith(b"data: ") or b"[DONE]" in raw:
                continue
            row = json.loads(raw[6:])
            if "error" in row:
                raise RuntimeError(row["error"])
            usage = row.get("usage") or usage
            for choice in row.get("choices", []):
                new = choice.get("token_ids") or []
                if new and first is None:
                    first = time.perf_counter()
                tokens.extend(new)
                text.append(choice.get("text") or "")
                lp = choice.get("logprobs") or {}
                def bits(value):
                    return struct.pack(">f",value).hex() if value is not None else None
                for value, top in zip(lp.get("token_logprobs",[]), lp.get("top_logprobs",[])):
                    logprobs.append(dict(bits=bits(value), top=[(k,bits(v)) for k,v in (top or {}).items()]))
    if not usage or len(tokens) != 8 or len(logprobs) != 8 or first is None or usage["prompt_tokens"] != len(ids):
        raise RuntimeError("Incomplete output/numerical evidence")
    return dict(prompt_tokens=len(ids), prompt_ids_sha256=hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
                token_ids=tokens, logprob_bits=logprobs, text="".join(text),
                ttft_s=first-start, wall_s=time.perf_counter()-start, usage=usage)


def compare(reference, observed):
    keys = ("prompt_ids_sha256", "token_ids", "logprob_bits", "text")
    if any(reference[key] != observed[key] for key in keys):
        raise RuntimeError("Strict diagnostic output comparison failed; do not weaken tolerance automatically")
    return dict(strict_exact=True, tolerance="NONE; established numerical reference unchanged")
