"""GPU test of kp_iq.engram_iq4 vs gguf-py IQ4_NL dequant (bf16-rounded). Usage: test_engram.py <out.json> <lib>"""
import sys, json
sys.path.append('/opt/deepseek-v41/kernels/kp_v41/iq2port/venv/lib/python3.12/site-packages')
import numpy as np, torch
from gguf import GGUFReader, dequantize
from gguf.constants import GGMLQuantizationType as Q
torch.ops.load_library(sys.argv[2])
p = '/mnt/llm-models/DeepSeek-V4.1-Flash-1017-GSQ-RCO/DeepSeek-V4.1-Flash-Engram-IQ4_NL.gguf'
t = GGUFReader(p, 'r').tensors[0]; off = int(t.data_offset)
vs, n = 5_000_000, 4096
raw = np.fromfile(p, dtype=np.uint8, count=n * 144, offset=off + vs * 144).reshape(n, 144)
ref = torch.from_numpy(np.stack([dequantize(raw[i], Q.IQ4_NL) for i in range(n)]).astype(np.float32)).to(torch.bfloat16)
tab = torch.from_numpy(raw.copy()).cuda()
T, TH, hs, lh = 64, 8, 2, 4
torch.manual_seed(0)
ids = torch.randint(vs - 100, vs + n + 100, (T, TH), dtype=torch.int64)
out = torch.empty(T, lh, 256, dtype=torch.bfloat16, device='cuda')
torch.ops.kp_iq.engram_iq4(ids.cuda(), tab, out, vs, vs + n, hs, lh, TH)
o = out.cpu(); bad = 0; owned = 0
for ti in range(T):
    for h in range(lh):
        i = int(ids[ti, hs + h])
        want = ref[i - vs] if vs <= i < vs + n else torch.zeros(256, dtype=torch.bfloat16)
        owned += int(vs <= i < vs + n); bad += int(not torch.equal(o[ti, h], want))
res = dict(rows=T * lh, owned=owned, mismatched_rows=bad, pass_=bad == 0)
print(json.dumps(res)); json.dump(res, open(sys.argv[1], 'w')); print('PASS' if bad == 0 else 'FAIL')
