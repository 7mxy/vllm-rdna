"""Lab window driver (CORRECTNESS_DRIVER hook of window_tune.sh): python -I window_driver.py <base> <out.json>
1) parity vs the 6.8 cache-off reference (prefix_probe, 8 requests, token ids + logprobs)
2) if PROF_LOAD=1: continuous decode load so the rocprof collection period (ROCPROF_PERIOD=DELAY:DUR:0, seconds from the
   serve unit's start) sees c1 for its first half and c2 for its second half
3) prefill 2K/8K/32K, decode c1, decode c2 (two parallel streams), GPU KV pool size from the serve log
Read-only against the lab server; writes only under the window OUT dir."""
import json, os, re, subprocess, sys, threading, time, urllib.request

B, OUTJ = sys.argv[1], sys.argv[2]
OUT = os.path.dirname(OUTJ)
P = '/opt/deepseek-v41/rebase-evidence/performance-implementation-20261129'
T = '/opt/deepseek-v41/kernels/tools'
SERVE_LOG = '/opt/deepseek-v41/kernels/kp_v41/arm0/out/serve.log'
res = {'start': time.time()}


def log(m):
    print('[drv] %s %s' % (time.strftime('%H:%M:%S', time.gmtime()), m), flush=True)


def save():
    json.dump(res, open(OUTJ, 'w'), indent=1)


def run(args, out, timeout):
    with open(os.path.join(OUT, out), 'a') as f:
        return subprocess.run(['python3'] + args, stdout=f, stderr=subprocess.STDOUT, timeout=timeout, cwd='/tmp').returncode


def unit_start():
    """Wall-clock start of this window's serve unit (rocprofv3 starts with it)."""
    u = subprocess.run(['systemctl', '--user', 'list-units', '--plain', '--no-legend', 'v41-arm-*'], capture_output=True, text=True).stdout.split()
    if not u:
        return None
    us = subprocess.run(['systemctl', '--user', 'show', u[0], '-p', 'ExecMainStartTimestampMonotonic', '--value'], capture_output=True, text=True).stdout.strip()
    return time.time() - (time.monotonic() - int(us) / 1e6)


def chat(prompt, max_tokens):
    body = dict(model='dsv4-flash', messages=[dict(role='user', content=prompt)], max_tokens=max_tokens, temperature=0)
    r = urllib.request.Request(B + '/v1/chat/completions', json.dumps(body).encode(), {'Content-Type': 'application/json'})
    return urllib.request.urlopen(r, timeout=900).read()


PROMPTS = ['Write a Python function that parses an nginx access log line into a dict, with error handling, and explain each step.',
           'Explain how a B-tree differs from an LSM tree for write-heavy workloads, with concrete trade-offs.',
           'Review this idea critically: caching JWT validation results in Redis keyed by token hash. List risks and mitigations.']


def load_until(t_end, conc):
    def worker(i):
        k = i
        while time.time() < t_end:
            try:
                chat(PROMPTS[k % 3], 300)
            except Exception as e:
                log('load err %r' % e)
                time.sleep(2)
            k += 1
    th = [threading.Thread(target=worker, args=(i,), daemon=True) for i in range(conc)]
    [t.start() for t in th]
    [t.join() for t in th]


# 2) profiler load
if os.environ.get('PROF_LOAD') == '1':
    delay, dur = [float(x) for x in os.environ['ROCPROF_PERIOD'].split(':')[:2]]
    t0 = unit_start()
    if t0 is None:
        res['prof'] = 'no unit start'
    else:
        p0, half = t0 + delay, dur / 2
        res['prof'] = dict(window_start=p0, now=time.time(), missed_c1=time.time() > p0)
        log('profile window starts in %.0f s (c1 %.0f s, then c2 %.0f s)' % (p0 - time.time(), half, half))
        if os.environ.get('PROF_MODE') == 'prefill':
            # one long prefill spanning the whole collection period (32K prompt ~60 s at ~520 tok/s)
            while time.time() < p0 - 8:
                time.sleep(1)
            res['prof']['probe_start'] = time.time()
            res['prof']['probe_rc'] = run(
                [T + '/prefill_probe.py', B, os.environ.get('PROF_PREFILL_TOK', '32000')],
                'prof-prefill.txt', 1200,
            )
            res['prof']['probe_end'] = time.time()
        else:
            load_until(p0 + half, 1)
            load_until(p0 + dur + 15, 2)
        log('profile load done')
    save()
    if os.environ.get('PROF_ONLY') == '1':
        prof = res['prof']
        covered = (
            isinstance(prof, dict) and prof.get('probe_rc') == 0
            and prof['probe_start'] <= p0 and prof['probe_end'] >= p0 + dur
        )
        sys.exit(0 if covered else 7)

# 1) parity
new_reference = os.environ.get('STAGE3_NEW_REFERENCE') == '1'
parity_args = [P + '/prefix_probe.py', '--expect-prefix', os.environ.get('PREFIX_EXPECT', 'off'), '--base', B, '--out', OUT + '/parity']
if not new_reference:
    parity_args += ['--reference', P + '/P1-prefix-control-001/result.json']
rc = run(parity_args, 'parity.log', 900)
try:
    r = json.load(open(OUT + '/parity/result.json'))
    if new_reference:
        c = [v['same_boot_repeat'] for x in r['cases'] for v in x['requests'] if v['repeat'] == 2]
        expected_comparisons = 4
    else:
        c = [v['versus_cache_off'] for x in r['cases'] for v in x['requests']]
        expected_comparisons = 8
    res['parity'] = 'PASS' if (rc == 0 and r['state'] == 'complete' and r['numerical_smoke_gate'] == 'pass'
                               and len(c) == expected_comparisons and
                               all(v == {'token_ids_equal': True, 'logprobs_equal': True} for v in c)) else 'FAIL'
except Exception as e:
    res['parity'] = 'ERROR %r' % e
log('parity %s' % res['parity']); save()

# 2b) long greedy texts (exactness signature): TEXT_OUT=path saves them, TEXT_REF=path compares
if os.environ.get('TEXT_OUT'):
    import hashlib
    LP = PROMPTS + ['Write a detailed explanation of how TCP congestion control works, covering slow start, congestion avoidance, fast retransmit and fast recovery.']
    texts = []
    for pr in LP:
        o = json.loads(chat(pr, 600))
        texts.append(o['choices'][0]['message'].get('content') or '')
        texts[-1] += '\n<reasoning>' + (o['choices'][0]['message'].get('reasoning_content') or o['choices'][0]['message'].get('reasoning') or '')
    json.dump(texts, open(os.environ['TEXT_OUT'], 'w'))
    res['text_sha'] = [hashlib.sha256(t.encode()).hexdigest()[:12] for t in texts]
    if os.environ.get('TEXT_REF') and os.path.exists(os.environ['TEXT_REF']):
        ref = json.load(open(os.environ['TEXT_REF']))
        res['text_same_as_ref'] = '%d/%d' % (sum(a == b for a, b in zip(texts, ref)), len(ref))
    log('texts %s %s' % (res['text_sha'], res.get('text_same_as_ref', '')))
    save()

# 2c) long-prompt exactness (LONG_OUT=path, LONG_REF=prod reference): ~9K and ~22K prompts, greedy 300 tok + logprobs
if os.environ.get('LONG_OUT'):
    lr = subprocess.run(['python3', '-I', '/opt/deepseek-v41/ar-opt/finetune/long_probe.py', B, os.environ['LONG_OUT']] +
                        ([os.environ['LONG_REF']] if os.environ.get('LONG_REF') else []), capture_output=True, text=True, timeout=3600)
    res['long'] = dict(rc=lr.returncode, out=lr.stdout[-1500:], err=lr.stderr[-500:])
    log('long rc=%d %s' % (lr.returncode, lr.stdout[-400:])); save()

# 3) speed
for n in (2000, 8000, 32000):
    run([T + '/prefill_probe.py', B, str(n)], 'speed.txt', 1200)
txt = open(OUT + '/speed.txt').read()
res['prefill'] = dict(zip(map(int, re.findall(r'"prompt_tokens": (\d+)', txt)), map(float, re.findall(r'"prefill_tok_s": ([0-9.]+)', txt))))
run([T + '/real_decode_probe.py', B], 'c1.txt', 900)
c2_args = [T + '/real_decode_probe.py', B]
if os.environ.get('C2_OVERLAP') == '1':
    c2_args.append('--stream-counts')


def run_c2(prefix):
    threads = [threading.Thread(target=run, args=(c2_args, f'{prefix}{stream}.txt', 900)) for stream in 'ab']
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()


run_c2('c2')


def mean(f):
    m = re.search(r'MEAN decode_tok_s ([0-9.]+)', open(os.path.join(OUT, f)).read())
    return float(m.group(1)) if m else None


res['c1'] = mean('c1.txt')
if os.environ.get('C1_REPEAT') == '1':
    run([T + '/real_decode_probe.py', B], 'c1b.txt', 900); res['c1b'] = mean('c1b.txt')


def measure_c2(prefix, result_suffix=''):
    streams_files = [f'{prefix}{stream}.txt' for stream in 'ab']
    res['c2_agg' + result_suffix] = round(sum(mean(name) or 0 for name in streams_files), 2)
    if os.environ.get('C2_OVERLAP') != '1':
        return
    streams = []
    for name in streams_files:
        with open(os.path.join(OUT, name)) as result:
            streams.append([json.loads(line)['stream_counts'] for line in result if line.startswith('{')])
    if len(streams[0]) != len(PROMPTS) or len(streams[1]) != len(PROMPTS):
        raise RuntimeError('Missing timed c2 streams')
    overlap_rates = []
    for pair in zip(*streams):
        start = max(counts[0][0] for counts in pair)
        end = min(counts[-1][0] for counts in pair)
        if end <= start:
            raise RuntimeError('The c2 decode streams did not overlap')
        emitted = 0
        for counts in pair:
            at_start = max((count for timestamp, count in counts if timestamp <= start), default=0)
            at_end = max((count for timestamp, count in counts if timestamp <= end), default=0)
            emitted += at_end - at_start
        overlap_rates.append(round(emitted * 1e9 / (end - start), 2))
    overlap_mean = round(sum(overlap_rates) / len(overlap_rates), 2)
    res['c2_overlap_rates' + result_suffix] = overlap_rates
    res['c2_overlap_agg' + result_suffix] = overlap_mean
    log('%s overlap rates %s (mean %s)' % (prefix, overlap_rates, overlap_mean))


measure_c2('c2')
if os.environ.get('C2_REPEAT') == '1':
    run_c2('c2-repeat')
    measure_c2('c2-repeat', '_repeat')

kv = re.findall(r'GPU KV cache size: ([\d,]+) tokens', open(SERVE_LOG, errors='replace').read())
res['kv_pool_tokens'] = int(kv[-1].replace(',', '')) if kv else None
res['p2p_lines'] = sorted(set(l.strip()[:160] for l in open(SERVE_LOG, errors='replace') if 'kp-v41-p2par' in l))[:12]
log('result %s' % {k: res[k] for k in ('parity', 'prefill', 'c1', 'c2_agg', 'kv_pool_tokens')})
save()
sys.exit(0 if res['parity'] == 'PASS' else 6)
