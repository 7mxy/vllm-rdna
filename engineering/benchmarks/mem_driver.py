"""Minimal lab driver: one short completion (proves the arm serves), then exit. usage: mem_driver.py BASE OUT"""
import json, sys, urllib.request
B, O = sys.argv[1], sys.argv[2]
o = json.load(urllib.request.urlopen(urllib.request.Request(B + '/v1/completions', json.dumps(dict(model='dsv4-flash', prompt='The capital of France is', max_tokens=8, temperature=0)).encode(), {'Content-Type': 'application/json'}), timeout=600))
json.dump({'text': o['choices'][0]['text']}, open(O, 'w')); print('OK', repr(o['choices'][0]['text']))
