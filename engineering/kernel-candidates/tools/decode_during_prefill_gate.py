"""How fast does a generating request run while another request prefills? Usage: decode_during_prefill_gate.py [base] [out.json]
Request A (chat, ordinary prompt) streams tokens; after 60 tokens request B (a fresh KP_DDP_TOKENS-token prompt, default
40000) is sent. Reports A's tok/s before B, during B's prefill and after B, B's TTFT and prefill tok/s."""
import json, os, random, sys, threading, time, urllib.request

BASE = sys.argv[1] if len(sys.argv) > 1 else os.environ.get('PROBE_BASE', 'http://127.0.0.1:18321')
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(os.environ.get('ARM_OUT', '.'), 'kp-decode-during-prefill.json')
TARGET = int(os.environ.get('KP_DDP_TOKENS', '40000'))
MODEL = 'dsv4-flash'
WORDS = ['ledger', 'harbor', 'signal', 'copper', 'meadow', 'vector', 'orbit', 'lantern', 'quartz', 'river', 'module', 'anchor']


def post(path, body, timeout=1800):
    return urllib.request.urlopen(urllib.request.Request(BASE + path, json.dumps(body).encode(), {'Content-Type': 'application/json'}), timeout=timeout)


def ntok(text):
    return json.load(post('/tokenize', {'model': MODEL, 'prompt': text}, 120))['count']


def main():
    rng = random.Random(int(time.time()))
    make = lambda n: 'Session %d. ' % rng.randrange(10**9) + ' '.join(rng.choice(WORDS) + ('.' if i % 11 == 10 else '') for i in range(n))
    n = TARGET; text = make(n); c = ntok(text); n = int(n * TARGET / c); text = make(n); c = ntok(text)
    stamps, stop = [], threading.Event()

    def run_a():
        body = dict(model=MODEL, messages=[dict(role='user', content='Write a very long, detailed tutorial on designing a URL shortener: '
                    'data model, hashing, collisions, caching, rate limiting, analytics, deployment. Do not stop early.')],
                    max_tokens=4000, temperature=0, stream=True)
        resp = post('/v1/chat/completions', body)
        for raw in resp:
            if stop.is_set():
                resp.close(); return
            line = raw.decode('utf-8', 'replace').strip()
            if line.startswith('data:') and not line.endswith('[DONE]'):
                delta = (json.loads(line[5:]).get('choices') or [{}])[0].get('delta') or {}
                if delta.get('content') or delta.get('reasoning_content') or delta.get('reasoning'):
                    stamps.append(time.perf_counter())

    thread = threading.Thread(target=run_a, daemon=True); thread.start()
    deadline = time.time() + 120
    while len(stamps) < 60 and time.time() < deadline:
        time.sleep(0.2)
    b_start = time.perf_counter()
    resp = post('/v1/completions', dict(model=MODEL, prompt=text, max_tokens=16, temperature=0, stream=True))
    b_first = None
    for raw in resp:
        line = raw.decode('utf-8', 'replace').strip()
        if line.startswith('data:') and not line.endswith('[DONE]') and b_first is None:
            b_first = time.perf_counter()
    b_end = time.perf_counter()
    time.sleep(8)
    a_end = time.perf_counter(); stop.set()

    def rate(lo, hi):
        k = sum(1 for s in stamps if lo <= s < hi)
        return round(k / (hi - lo), 2) if hi > lo else None, k

    # stream chunks may carry several tokens when speculation accepts more than one; chunk rate is a lower bound on tok/s
    before, during, after = rate(stamps[10] if len(stamps) > 10 else b_start - 1, b_start), rate(b_start, b_first or b_end), rate(b_end, a_end)
    gaps = [b - a for a, b in zip(stamps, stamps[1:]) if b_start <= a < (b_first or b_end)]
    out = dict(base=BASE, b_prompt_tokens=c, b_ttft_s=round((b_first or b_end) - b_start, 1),
               b_prefill_tok_s=round(c / ((b_first or b_end) - b_start), 1), a_chunks_per_s_before=before[0], a_chunks_per_s_during=during[0],
               a_chunks_per_s_after=after[0], a_chunks_during=during[1], a_max_gap_s_during=round(max(gaps), 2) if gaps else None)
    json.dump(out, open(OUT, 'w'), indent=1)
    print('KP_DDP', json.dumps(out), flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
