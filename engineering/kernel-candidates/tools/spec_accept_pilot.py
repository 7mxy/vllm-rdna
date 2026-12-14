"""Drive ~N real bug-hunt prompts through the server to accumulate the per-position acceptance histogram
(paired with DSV4_KP_SPEC_ACCEPT=1). Writes $ARM_OUT/kp-spec-pilot.json (prompts driven) + verdict.json.
Usage: spec_accept_pilot.py [base]  env KP_SPEC_N (default 100), KP_SPEC_MAXTOK (default 200)."""
import glob, json, os, random, sys, urllib.request
BASE = sys.argv[1] if len(sys.argv) > 1 else os.environ.get('PROBE_BASE', 'http://127.0.0.1:18321')
N = int(os.environ.get('KP_SPEC_N', '100')); MAXTOK = int(os.environ.get('KP_SPEC_MAXTOK', '200'))


def post(prompt):
    b = {'model': 'dsv4-flash', 'prompt': prompt, 'max_tokens': MAXTOK, 'temperature': 0}
    try:
        urllib.request.urlopen(urllib.request.Request(BASE + '/v1/completions', json.dumps(b).encode(),
                               {'Content-Type': 'application/json'}), timeout=600).read()
        return True
    except Exception:
        return False


def main():
    files = []
    for d in sorted(glob.glob('/opt/deepseek-v41/archive/bounty-orchestrator/runs/*/*/')):
        for n in ('hunter-prompt.md', 'skeptic-prompt.md', 'orchestrator-prompt.md'):
            p = os.path.join(d, n)
            if os.path.exists(p) and 400 < os.path.getsize(p) < 180000:
                files.append(p)
    random.seed(7); random.shuffle(files); files = files[:N]
    driven = 0
    for p in files:
        prompt = open(p).read()[:60000] + "\n\nContinue the analysis:"
        driven += 1 if post(prompt) else 0
        if driven % 20 == 0:
            print('driven', driven, flush=True)
    arm = os.environ.get('ARM_OUT', '.')
    json.dump(dict(driven=driven, n=len(files), maxtok=MAXTOK), open(os.path.join(arm, 'kp-spec-pilot.json'), 'w'))
    json.dump(dict(p2p_gather=True, _run_id=os.environ.get('DSV4_RUN_ID'), _revision=os.environ.get('DSV4_EXPERIMENT_REVISION')),
              open(os.path.join(arm, 'verdict.json'), 'w'))
    print('SPEC_PILOT driven', driven, flush=True)


if __name__ == '__main__':
    main()
