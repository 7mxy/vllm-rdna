"""Prompt-recall probe: does the engine read its own prompt back correctly during decode?
Builds a list of N labelled random numbers (fixed seed), asks for several entries, greedy, no thinking needed (short answers).
Usage: recall_probe.py <base_url_v1> <model> <out.json> [n_items ...]   e.g. 40 200 800 (~10 tok/item)
Scores exact-match per question; also a "copy the options" task modelled on the GPQA failure (multiple-choice echo)."""
import json, random, sys, time, urllib.request

base, model, out = sys.argv[1], sys.argv[2], sys.argv[3]
sizes = [int(x) for x in sys.argv[4:]] or [40, 200, 800]


def chat(msg, max_tokens=600):
    body = dict(model=model, messages=[{"role": "user", "content": msg}], temperature=0, max_tokens=max_tokens, seed=7)
    r = urllib.request.urlopen(urllib.request.Request(base + "/chat/completions", json.dumps(body).encode(),
                                                      {"Content-Type": "application/json"}), timeout=3600)
    d = json.loads(r.read())
    m = d["choices"][0]["message"]
    return (m.get("content") or ""), (m.get("reasoning_content") or m.get("reasoning") or ""), d["choices"][0]["finish_reason"]


res = dict(base=base, model=model, ts=time.strftime("%FT%TZ", time.gmtime()), recall=[], echo=[])
for n in sizes:
    rng = random.Random(1000 + n)
    vals = [rng.randint(100, 999) for _ in range(n)]
    lst = "\n".join(f"item {i + 1}: {v}" for i, v in enumerate(vals))
    qs = sorted(rng.sample(range(n), min(6, n)))
    for q in qs:
        msg = f"{lst}\n\nWhat is the value of item {q + 1}? Reply with only the number."
        c, r, f = chat(msg)
        ok = str(vals[q]) in c.strip().split()[-1:] or c.strip() == str(vals[q])
        res["recall"].append(dict(n=n, item=q + 1, want=vals[q], got=c.strip()[:40], finish=f, ok=bool(ok), reasoning_len=len(r)))
        print(json.dumps(res["recall"][-1]), flush=True)
# echo task: like the GPQA failure (model misread "C) 11")
opts = [("14", "12", "11", "10"), ("7.5", "7.25", "7.05", "7.0"), ("CH3", "CH2", "C2H5", "C3H7")]
for o in opts:
    msg = ("Here is a multiple-choice question.\nHow many carbon atoms are in product 3?\n\n" +
           "\n".join(f"{l}) {v}" for l, v in zip("ABCD", o)) + "\n\nDo not answer it. Repeat the four options exactly, one per line.")
    c, r, f = chat(msg)
    want = [f"{l}) {v}" for l, v in zip("ABCD", o)]
    ok = all(w in c for w in want)
    res["echo"].append(dict(opts=o, got=c.strip()[:200], finish=f, ok=bool(ok)))
    print(json.dumps(res["echo"][-1]), flush=True)
res["recall_acc"] = sum(x["ok"] for x in res["recall"]) / max(1, len(res["recall"]))
res["echo_acc"] = sum(x["ok"] for x in res["echo"]) / max(1, len(res["echo"]))
json.dump(res, open(out, "w"), indent=1)
print("RECALL", res["recall_acc"], "ECHO", res["echo_acc"])
