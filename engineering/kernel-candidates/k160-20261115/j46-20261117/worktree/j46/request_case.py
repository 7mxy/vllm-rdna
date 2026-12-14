"""Public-API-only client: fresh-process cold proof; no development endpoints."""
import hashlib
import json
import math
import random
import re
import struct
import time
import urllib.request

BASE = "http://127.0.0.1:18321"
MODEL = "dsv4-flash"
COMPLETION_FIELDS = {"model","prompt","max_tokens","temperature","seed","stream","return_token_ids","logprobs","stream_options","cache_salt"}
METRICS = {"running":"vllm:num_requests_running","waiting":"vllm:num_requests_waiting",
    "queries":"vllm:prefix_cache_queries_total","hits":"vllm:prefix_cache_hits_total",
    "external_hits":"vllm:external_prefix_cache_hits_total","preemptions":"vllm:num_preemptions_total"}


def post(path, body=None, timeout=800):
    if path not in {"/tokenize","/v1/completions"}:
        raise ValueError("Unsupported/nonpublic profiling POST endpoint: "+path)
    return urllib.request.urlopen(urllib.request.Request(BASE+path,
        json.dumps(body or {}).encode(), {"Content-Type":"application/json"}), timeout=timeout)


def get(path, base=BASE):
    if path not in {"/health","/v1/models","/openapi.json","/metrics"}:
        raise ValueError("Unknown profiling GET endpoint")
    return urllib.request.urlopen(urllib.request.Request(base+path,method="GET"),timeout=5)


def variants(schema, components):
    if "$ref" in schema:
        return variants(components[schema["$ref"].split("/")[-1]],components)
    if "anyOf" in schema or "oneOf" in schema:
        return [v for item in schema.get("anyOf",schema.get("oneOf",[])) for v in variants(item,components)]
    result=[dict(schema.get("properties",{}))]
    for item in schema.get("allOf",[]):
        result=[dict(a,**b) for a in result for b in variants(item,components)]
    return result


def audit_schema(schema):
    paths=schema["paths"]
    for path,method in (("/health","get"),("/v1/models","get"),("/metrics","get"),("/tokenize","post"),("/v1/completions","post")):
        if method not in paths.get(path,{}): raise ValueError(f"Missing required {method.upper()} {path}")
    components=schema.get("components",{}).get("schemas",{})
    for path,required in (("/tokenize",{"model","prompt"}),("/v1/completions",COMPLETION_FIELDS)):
        request_schema=paths[path]["post"]["requestBody"]["content"]["application/json"]["schema"]
        if not any(required <= set(v) for v in variants(request_schema,components)):
            raise ValueError("Required request fields unsupported: "+path)
    return dict(required_routes_verified=True,request_fields_verified=True,
                public_cache_reset_present="post" in paths.get("/reset_prefix_cache",{}),
                cache_isolation="Fresh TP4 process per measurement; no reset HTTP operation used")


def audit_server(base=BASE):
    with get("/health",base) as response:
        if response.status!=200: raise ValueError("Unhealthy server")
    with get("/v1/models",base) as response: models=json.load(response)["data"]
    matches=[row for row in models if row["id"]==MODEL and row.get("max_model_len")==204800]
    if len(matches)!=1: raise ValueError("Unexpected model/context")
    with get("/openapi.json",base) as response: schema=json.load(response)
    audit=audit_schema(schema)
    with get("/metrics",base) as response: metrics=parse_metrics(response.read().decode())
    audit.update(model=matches[0],metrics=metrics,authentication="Public required GETs succeeded without credentials; no API-key runtime flag may be introduced")
    return audit


def parse_metrics(text):
    result={}
    for key,name in METRICS.items():
        values=[float(line.rsplit(None,1)[-1]) for line in text.splitlines()
                if line.startswith(name+"{") or line.startswith(name+" ")]
        if len(values)!=1 or not math.isfinite(values[0]) or values[0]<0:
            raise ValueError("Missing/ambiguous/invalid cache-proof metric: "+name)
        result[key]=values[0]
    return result


def metrics():
    with get("/metrics") as response: return parse_metrics(response.read().decode())


def idle_metrics():
    deadline=time.monotonic()+30
    while True:
        row=metrics()
        if row["running"]==row["waiting"]==0: return row
        if time.monotonic()>=deadline: raise RuntimeError("Experimental request queue did not drain")
        time.sleep(1)


def cold_proof(before, after, usage):
    if after["queries"]<=before["queries"]: raise ValueError("Prefix lookup counter did not advance; cold state unproven")
    if any(after[k]!=before[k] for k in ("hits","external_hits","preemptions")):
        raise ValueError("Cached tokens or preemption observed; refusing cold claim")
    details=usage.get("prompt_tokens_details") or {}
    if details.get("cached_tokens",0)!=0: raise ValueError("Usage reports cached tokens")
    return dict(cold_prefix_verified=True,before=before,after=after,
                cached_tokens_delta=0,external_cached_tokens_delta=0,preemptions_delta=0)


def await_cold_proof(before, usage):
    deadline=time.monotonic()+30
    while True:
        after=metrics()
        if after["queries"]>before["queries"]:
            return cold_proof(before,after,usage)
        if time.monotonic()>=deadline: raise RuntimeError("Cache metrics did not provide fresh request evidence")
        time.sleep(1)


def prompt(size):
    rng = random.Random(20261115+size)
    words = ["ledger","harbor","signal","copper","meadow","vector","orbit","lantern","quartz","river","module","anchor"]
    text = f"K160 qualification size {size}. " + " ".join(rng.choice(words) for _ in range(size))
    with post("/tokenize", dict(model=MODEL, prompt=text)) as response:
        ids = json.load(response)["tokens"]
    if len(ids) < size or any(type(v) is not int or v<0 for v in ids):
        raise RuntimeError("Insufficient tokenized input")
    return ids[:size]


def decode_stream(response, prompt_count, start):
    first=None
    tokens, logprobs, text, usage = [], [], [], None
    done,finished=False,False
    for raw in response:
        if time.perf_counter()-start>800: raise TimeoutError("Client wall budget exceeded")
        if not raw.startswith(b"data: "): continue
        if raw[6:].strip()==b"[DONE]":
            done=True
            break
        row=json.loads(raw[6:])
        if "error" in row: raise RuntimeError(row["error"])
        usage=row.get("usage") or usage
        for choice in row.get("choices",[]):
            if choice.get("index",0)!=0: raise ValueError("Unexpected extra completion choice")
            new=choice.get("token_ids") or []
            if any(type(v) is not int or v<0 for v in new): raise ValueError("Invalid token IDs")
            if new and first is None: first=time.perf_counter()
            tokens.extend(new)
            text.append(choice.get("text") or "")
            lp=choice.get("logprobs") or {}
            values,tops=lp.get("token_logprobs",[]),lp.get("top_logprobs",[])
            if len(values)!=len(tops) or len(values)!=len(new): raise ValueError("Token/logprob arrays do not align")
            def bits(value):
                if not isinstance(value,(int,float)) or not math.isfinite(value): raise ValueError("Invalid logprob")
                return struct.pack(">f",value).hex()
            for value,top in zip(values,tops):
                if not isinstance(top,dict) or not top: raise ValueError("Missing ordered top-k")
                logprobs.append(dict(bits=bits(value),top=[(k,bits(v)) for k,v in top.items()]))
            finish=choice.get("finish_reason")
            if finish is not None:
                if finish not in {"stop","length"}: raise RuntimeError("Unexpected finish reason: "+str(finish))
                finished=True
    if (not done or not finished or not usage or first is None or not 1<=len(tokens)<=8 or
        len(logprobs)!=len(tokens) or usage.get("completion_tokens")!=len(tokens) or usage.get("prompt_tokens")!=prompt_count):
        raise RuntimeError("Incomplete output/numerical evidence")
    return dict(token_ids=tokens,logprob_bits=logprobs,text="".join(text),usage=usage,ttft_s=first-start)


def request(ids, *, cache_salt, before_send=None):
    if not isinstance(cache_salt,str) or not 1<=len(cache_salt)<=128 or any(c in cache_salt for c in "@/\\\0"):
        raise ValueError("Invalid cache namespace")
    before=idle_metrics()
    if before_send is not None: before_send()
    start, first = time.perf_counter(), None
    with post("/v1/completions", dict(model=MODEL, prompt=ids, max_tokens=8,
        temperature=0, seed=0, stream=True, return_token_ids=True, logprobs=5,
        cache_salt=cache_salt,stream_options=dict(include_usage=True))) as response:
        result=decode_stream(response,len(ids),start)
    result.update(prompt_tokens=len(ids),prompt_ids_sha256=hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
                  wall_s=time.perf_counter()-start,cache_salt=cache_salt)
    result["cache_proof"]=await_cold_proof(before,result["usage"])
    return result


def canonical(value):
    # Evidence reused from disk is JSON-decoded (lists); fresh in-memory rows use
    # tuples. Compare the serialized form so container type never masquerades as a
    # numerical difference. Hex bit strings and token IDs stay compared exactly.
    return json.loads(json.dumps(value))


def compare(reference, observed):
    keys = ("prompt_ids_sha256", "token_ids", "logprob_bits", "text", "cache_salt")
    if any(canonical(reference[key]) != canonical(observed[key]) for key in keys):
        raise RuntimeError("Strict diagnostic output comparison failed; do not weaken tolerance automatically")
    return dict(strict_exact=True, tolerance="NONE; established numerical reference unchanged")
