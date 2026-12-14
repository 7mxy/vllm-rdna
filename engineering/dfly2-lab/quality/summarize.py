#!/usr/bin/env python3
"""Summarize V4.1 quality runs. Usage (inspect venv):
  /opt/deepseek-v41/archive/bench-public/venv/inspect/bin/python summarize.py [run_dir ...]   (default: every quality/<label>-<stamp>/ dir)
Prints one row per (run, task): accuracy, stderr, n, mean output tokens, wall minutes. Appends rows to quality/quality-results.jsonl."""
import glob, json, os, sys
from inspect_ai.log import read_eval_log

Q = os.path.dirname(os.path.abspath(__file__))
dirs = sys.argv[1:] or sorted(d for d in glob.glob(os.path.join(Q, '*-2026*')) if os.path.isdir(d) and not os.path.basename(d).startswith('window-'))
rows = []
for d in dirs:
    for f in sorted(glob.glob(os.path.join(d, '*.eval'))):
        log = read_eval_log(f, header_only=True)
        task = log.eval.task.split('/')[-1]
        acc = se = None
        if log.results and log.results.scores:
            m = log.results.scores[0].metrics
            acc = m.get('accuracy').value if 'accuracy' in m else None
            se = m.get('stderr').value if 'stderr' in m else None
        n = log.results.completed_samples if log.results else 0
        toks = None
        if log.stats and log.stats.model_usage:
            u = list(log.stats.model_usage.values())[0]
            toks = round(u.output_tokens / max(n, 1))
        mins = None
        if log.stats and log.stats.started_at and log.stats.completed_at:
            from datetime import datetime
            mins = round((datetime.fromisoformat(log.stats.completed_at) - datetime.fromisoformat(log.stats.started_at)).total_seconds() / 60, 1)
        r = dict(run=os.path.basename(d), task=task, status=log.status, accuracy=acc, stderr=se, n=n, mean_out_tokens=toks, minutes=mins)
        rows.append(r)
        print(f"{r['run']:<40} {task:<14} {str(log.status):<9} acc={acc if acc is None else round(acc,3)} se={se if se is None else round(se,3)} n={n} out_tok={toks} min={mins}")
with open(os.path.join(Q, 'quality-results.jsonl'), 'a') as fh:
    for r in rows:
        fh.write(json.dumps(r) + '\n')
