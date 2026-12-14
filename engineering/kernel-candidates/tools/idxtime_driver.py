"""ShardQ ceiling measurement gate. Sends prefills of several lengths against the window server so the
kp_indexer_timing hook records per-call GPU ms for the INDEXER vs the sparse-MLA ATTENTION sub-calls,
then aggregates the per-worker JSONs and prints the indexer's share of prefill.

The achievable ShardQ prefill gain is bounded by:
    indexer_fraction_of_step * (1 - 1/tp)  -  allgather(T*512 int32) cost
where indexer_fraction_of_step = indexer_ms / total_prefill_step_ms. This gate gives
indexer_ms and attn_ms; combine with the known prefill step total (~1143 ms at 510 rows, RESULTS j16kt5)
to get the fraction of the whole step.

Usage: idxtime_driver.py <base_url> [out_dir]. Reads DSV4_KP_IDXTIME_DIR for the hook's JSONs.
Exit 0 always (measurement, non-blocking).
"""
import glob, json, os, sys, time, urllib.request

BASE = sys.argv[1] if len(sys.argv) > 1 else 'http://127.0.0.1:18321'
OUT = sys.argv[2] if len(sys.argv) > 2 else os.environ.get('ARM_OUT', '.')
IDXDIR = os.environ.get('DSV4_KP_IDXTIME_DIR', '/tmp/idxtime')
# target prompt token counts (prefill sizes). filler ~1 token/word.
LENS = [int(x) for x in os.environ.get('KP_IDXTIME_LENS', '4000,16000,64000,128000').split(',')]


def complete(prompt, n=4):
    b = {'model': 'dsv4-flash', 'prompt': prompt, 'max_tokens': n, 'temperature': 0, 'seed': 0}
    req = urllib.request.Request(BASE + '/v1/completions', json.dumps(b).encode(),
                                 {'Content-Type': 'application/json'})
    r = urllib.request.urlopen(req, timeout=1200).read()
    return json.loads(r)


def make_prompt(approx_tokens):
    # distinct, non-repeating-ish filler so prefix caching across sizes doesn't collapse the work
    words = []
    i = 0
    while len(words) < approx_tokens:
        words.append('item%d' % i)
        i += 1
    return ' '.join(words)


def read_hook():
    agg = {'indexer_ms': 0.0, 'attn_ms': 0.0, 'indexer_calls': 0, 'attn_calls': 0, 'per_pid': [], 'rows_hist': {}}
    for p in glob.glob(os.path.join(IDXDIR, 'idxtime-pid*.json')):
        try:
            d = json.load(open(p))
        except Exception:
            continue
        agg['indexer_ms'] += d.get('indexer_ms_total', 0.0)
        agg['attn_ms'] += d.get('attn_ms_total', 0.0)
        agg['indexer_calls'] += d.get('indexer_calls', 0)
        agg['attn_calls'] += d.get('attn_calls', 0)
        agg['per_pid'].append({'pid': d.get('pid'), 'idx_frac_of_pair': d.get('indexer_fraction_of_pair')})
        for b, h in (d.get('rows_hist') or {}).items():
            a = agg['rows_hist'].setdefault(b, {'n': 0, 'idx_ms': 0.0, 'attn_ms': 0.0})
            a['n'] += h['n']; a['idx_ms'] += h['idx_ms']; a['attn_ms'] += h['attn_ms']
    return agg


def main():
    for L in LENS:
        pr = make_prompt(L)
        t0 = time.time()
        try:
            res = complete(pr)
            usage = res.get('usage', {})
            print('IDXTIME sent len~%d prompt_tokens=%s wall=%.1fs'
                  % (L, usage.get('prompt_tokens', '?'), time.time() - t0), flush=True)
        except Exception as e:
            print('IDXTIME len~%d ERROR %r' % (L, repr(e)[:200]), flush=True)
        time.sleep(2)
    time.sleep(3)  # let the hook flush
    agg = read_hook()
    idx = agg['indexer_ms']; attn = agg['attn_ms']
    pair = idx + attn
    print('IDXTIME indexer_ms=%.1f attn_ms=%.1f indexer_frac_of_pair=%.3f calls idx=%d attn=%d'
          % (idx, attn, idx / max(1e-9, pair), agg['indexer_calls'], agg['attn_calls']), flush=True)
    for b in sorted(agg['rows_hist'], key=lambda x: int(x)):
        h = agg['rows_hist'][b]
        pr2 = h['idx_ms'] + h['attn_ms']
        print('IDXTIME rows~%s n=%d idx_ms=%.1f attn_ms=%.1f idx_frac_of_pair=%.3f'
              % (b, h['n'], h['idx_ms'], h['attn_ms'], h['idx_ms'] / max(1e-9, pr2)), flush=True)
    # ShardQ ceiling given the pair fraction and a measured/known prefill step total share for indexer+attn.
    # indexer+attn was ~13% of the 510-row step (RESULTS j16kt5: 148/1143). Scale by the measured idx share.
    pair_frac_of_step = float(os.environ.get('KP_IDXTIME_PAIR_STEP_FRAC', '0.13'))
    idx_frac_of_step = pair_frac_of_step * (idx / max(1e-9, pair))
    tp = int(os.environ.get('KP_IDXTIME_TP', '4'))
    ceiling = idx_frac_of_step * (1 - 1.0 / tp)
    print('IDXTIME ESTIMATE indexer_frac_of_step~%.3f -> ShardQ prefill ceiling (pre-comm) ~%.1f%%'
          % (idx_frac_of_step, 100 * ceiling), flush=True)
    json.dump({'agg': agg, 'idx_frac_of_pair': idx / max(1e-9, pair),
               'pair_frac_of_step_assumed': pair_frac_of_step, 'idx_frac_of_step_est': idx_frac_of_step,
               'shardq_ceiling_pre_comm': ceiling},
              open(os.path.join(OUT, 'idxtime-summary.json'), 'w'), indent=1)
    sys.exit(0)


if __name__ == '__main__':
    main()
