"""Capture two unchanged baselines, then enable local old/old/new MoE comparisons.
This diagnoses a failed gate; it never approves a speed result or changes precision.
"""
import json
from pathlib import Path
import subprocess as sp
import sys
import urllib.request

HERE = Path(__file__).resolve().parent
CAPTURE = Path('/opt/deepseek-v41/kernels/kp_v41/arm0/tools/ref_capture.py')
BASE, OUT = sys.argv[1:3]
outdir = Path(OUT).parent
marker = HERE / 'enable-moe-compare'
marker.unlink(missing_ok=True)


def capture(name):
    out = outdir / (name + '.json')
    sp.run([sys.executable, '-I', str(CAPTURE), 'capture', BASE, str(out), '--long'],
           check=True, timeout=900)
    return out


def compare(a, b):
    first, second = [json.loads(p.read_text()) for p in (a, b)]
    rows = []
    for x, y in zip(first, second):
        rows.append(dict(prompt=x['i'], prompt_equal=x['i'] == y['i'] and x['prompt_tokens'] == y['prompt_tokens'],
                         tokens_equal=x['tokens'] == y['tokens'],
                         logprobs_equal=x['lp'] == y['lp']))
    return dict(exact=len(first) == len(second) == 10 and all(
        r['prompt_equal'] and r['tokens_equal'] and r['logprobs_equal'] for r in rows), rows=rows)


def medium_repeats():
    rows = []
    for count in (64, 256, 512, 850):
        prompt = ' '.join('record %d: value %d;' % (i, (i * 7919 + 1) % 9000 + 1000)
                          for i in range(count)) + '\nThe value of record 17 is'
        responses = []
        for _ in range(2):
            req = urllib.request.Request(BASE + '/v1/completions', json.dumps(dict(
                model='dsv4-flash', prompt=prompt, max_tokens=16, temperature=0, logprobs=1)).encode(),
                {'Content-Type': 'application/json'})
            with urllib.request.urlopen(req, timeout=300) as response:
                responses.append(json.load(response))
        a, b = [r['choices'][0]['logprobs'] for r in responses]
        rows.append(dict(prompt_tokens=responses[0]['usage']['prompt_tokens'],
                         tokens_equal=a['tokens'] == b['tokens'],
                         logprobs_equal=a['token_logprobs'] == b['token_logprobs'],
                         first_logprob_equal=a['token_logprobs'][:1] == b['token_logprobs'][:1]))
    return rows


result = {'purpose': 'correctness investigation only', 'pass': False}


def checkpoint():
    Path(OUT).write_text(json.dumps(result, indent=2) + '\n')


try:
    first = capture('baseline-a')
    result['phase'] = 'first baseline captured'
    checkpoint()
    second = capture('baseline-b')
    result['same_server_repeat'] = compare(first, second)
    result['historical_reference'] = compare(
        Path('/opt/deepseek-v41/rebase-evidence/ref/ref-M2048.json'), first)
    result['phase'] = 'baseline repeatability measured'
    checkpoint()
    result['medium_context_repeats'] = medium_repeats()
    result['phase'] = 'medium context repeats measured'
    checkpoint()
    # The model still returns the old path; this marker enables side comparisons.
    marker.touch()
    probe = capture('baseline-with-local-comparisons')
    result['instrumented_vs_baseline'] = compare(first, probe)
except Exception as e:
    result['error'] = repr(e)
finally:
    marker.unlink(missing_ok=True)
    log = outdir.parent / 'serve.log'
    text = log.read_text(errors='replace') if log.exists() else ''
    lines = [s for s in text.splitlines() if 'IQ_COMPARE rank' in s]
    result['local_comparisons'] = lines
    result['local_comparisons_observed'] = len(lines)
    import re
    coverage = {(int(r), int(layer)) for r, layer in re.findall(
        r'IQ_COMPARE rank(\d+) layer=(\d+) phase=prefill', text)}
    result['local_prefill_coverage_rank_layers'] = len(coverage)
    result['local_paths_equal'] = len(coverage) == 160 and all(
        'old_repeat=True old_vs_new=True' in s for s in lines)
    result['pass'] = (result.get('same_server_repeat', {}).get('exact', False)
                      and result.get('historical_reference', {}).get('exact', False)
                      and result.get('instrumented_vs_baseline', {}).get('exact', False)
                      and all(r['tokens_equal'] and r['logprobs_equal']
                              for r in result.get('medium_context_repeats', []))
                      and result['local_paths_equal'] and 'error' not in result)
    result['phase'] = 'finished'
    checkpoint()
    print('CORRECTNESS', json.dumps(result), flush=True)
sys.exit(0 if result['pass'] else 6)
