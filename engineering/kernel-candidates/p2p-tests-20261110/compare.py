"""compare.py <ref.json> <test.json>...: exactness (texts) + perf of client.py reports."""
import json, sys
def texts(d):
    return [d.get('warm', {}).get('text'), d.get('c1', {}).get('text')] + [r.get('text') for r in d.get('c4', {}).get('requests', [])]
ref = json.load(open(sys.argv[1]))
for p in sys.argv[2:]:
    d = json.load(open(p))
    m = [a == b for a, b in zip(texts(ref), texts(d))]
    c1, c4 = d.get('c1', {}), d.get('c4', {})
    print(json.dumps(dict(file=p, exact=all(m) and len(m) == 6, match=m, prefill_8k=c1.get('prefill_tok_s'), c1_decode=c1.get('decode_tok_s'),
                          c4_agg=c4.get('agg_tok_s_incl_prefill'), c4_decode=c4.get('per_request_decode_tok_s'), c4_max_ttft=c4.get('max_ttft_s'), error=d.get('error'))))
