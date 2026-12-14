"""Summarize FT55-optrace.json: op counts per (op, top stack frame), trim candidates first."""
import json, sys, collections
d = json.load(open(sys.argv[1]))
ops = d['ops']
print('ops', len(ops), 'T', d['T'])
c = collections.Counter(); ex = {}
for o in ops:
    k = (o['op'], o['stack'][-1] if o['stack'] else '?', o['stack'][-2] if len(o['stack']) > 1 else '')
    c[k] += 1; ex.setdefault(k, o['args'])
trim = ('fill', 'zero', 'copy', 'cat', 'stack', 'clone', 'contiguous', 'add', 'empty', 'index', 'to_copy', 'mul', 'view')
for k, v in c.most_common():
    if v >= 20:
        print('%5d %-38s %-55s %-45s %s' % (v, k[0][:38], k[1][:55], k[2][:45], ex[k][:3]))
