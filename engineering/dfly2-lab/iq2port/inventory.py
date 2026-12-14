"""Inventory a (split) GGUF: tensor name, ggml type, shape, bytes. Writes inventory.json + a type summary. Reads headers only (mmap)."""
import sys, json, glob, collections
from gguf import GGUFReader
paths = sorted(glob.glob(sys.argv[1]))
out = []; kv = {}
for p in paths:
    r = GGUFReader(p, 'r')
    if not kv:
        for f in r.fields.values():
            try:
                v = f.contents()
            except Exception:
                continue
            if isinstance(v, (list,)) and len(v) > 16: v = f"<list len {len(v)}>"
            kv[f.name] = v
    for t in r.tensors:
        out.append(dict(file=p.split('/')[-1][-20:], name=t.name, type=t.tensor_type.name, shape=[int(x) for x in t.shape], nbytes=int(t.n_bytes)))
json.dump(dict(kv=kv, tensors=out), open(sys.argv[2], 'w'), indent=0, default=str)
s = collections.defaultdict(lambda: [0, 0])
for t in out:
    k = (t['type'], t['name'].split('.')[-2] if t['name'].count('.') >= 2 else t['name'])
    s[k][0] += 1; s[k][1] += t['nbytes']
for k, (n, b) in sorted(s.items(), key=lambda x: -x[1][1])[:40]:
    print(f"{k[0]:<8} {k[1]:<28} n={n:<5} {b/1e9:8.2f} GB")
print('tensors', len(out), 'total GB', round(sum(t['nbytes'] for t in out)/1e9, 2))
