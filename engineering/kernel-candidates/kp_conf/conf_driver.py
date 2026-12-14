"""Driver for the confidence-calibration window. Phase A: N real bug-hunt prompts at c1 (calibration rows).
Phase B: c = 2, 3, 4 concurrent chat prompts (phase-timer forward ms at 8 / 12 / 16 rows + wall tok/s).
Usage: conf_driver.py BASE OUT_JSON   env KP_N (30) KP_CHARS (24000) KP_MAXTOK (250)"""
import concurrent.futures, glob, json, os, random, sys, time, urllib.request
BASE, OUT = sys.argv[1], sys.argv[2]
N = int(os.environ.get('KP_N', '30')); CHARS = int(os.environ.get('KP_CHARS', '24000')); MAXTOK = int(os.environ.get('KP_MAXTOK', '250'))
CHAT = [
    'Write a Python function that parses an nginx access log line into a dict, with error handling, and explain each step.',
    'Explain how a B-tree differs from an LSM tree for write-heavy workloads, with concrete trade-offs.',
    'Review this idea critically: caching JWT validation results in Redis keyed by token hash. List risks and mitigations.',
    'Describe how to bisect a performance regression across 200 commits in a C++ project, with concrete commands.',
]


def post(path, body, timeout=900):
    t = time.perf_counter()
    try:
        r = json.loads(urllib.request.urlopen(urllib.request.Request(BASE + path, json.dumps(body).encode(),
                       {'Content-Type': 'application/json'}), timeout=timeout).read())
        u = r.get('usage', {})
        return dict(ok=True, s=round(time.perf_counter() - t, 2), pt=u.get('prompt_tokens'), ct=u.get('completion_tokens'))
    except Exception as e:
        return dict(ok=False, s=round(time.perf_counter() - t, 2), err=repr(e)[:200])


def main():
    res = dict(a=[], b={})
    files = []
    for d in sorted(glob.glob('/opt/deepseek-v41/archive/bounty-orchestrator/runs/*/*/')):
        for n in ('hunter-prompt.md', 'skeptic-prompt.md', 'orchestrator-prompt.md'):
            p = os.path.join(d, n)
            if os.path.exists(p) and 400 < os.path.getsize(p) < 180000:
                files.append(p)
    random.seed(11); random.shuffle(files)
    for p in files[:N]:
        prompt = open(p, errors='replace').read()[:CHARS] + "\n\nContinue the analysis:"
        res['a'].append(post('/v1/completions', dict(model='dsv4-flash', prompt=prompt, max_tokens=MAXTOK, temperature=0)))
        json.dump(res, open(OUT, 'w'))
    for c in (2, 3, 4):
        for rep in range(2):
            t = time.perf_counter()
            with concurrent.futures.ThreadPoolExecutor(c) as ex:
                rs = list(ex.map(lambda q: post('/v1/chat/completions', dict(model='dsv4-flash', max_tokens=300, temperature=0,
                          messages=[dict(role='user', content=q)])), CHAT[:c]))
            wall = time.perf_counter() - t
            res['b'].setdefault(str(c), []).append(dict(wall=round(wall, 2), agg_tok_s=round(sum(r.get('ct') or 0 for r in rs) / wall, 2), reqs=rs))
            json.dump(res, open(OUT, 'w'))
    print('CONF_DRIVER done', flush=True)


if __name__ == '__main__':
    main()
