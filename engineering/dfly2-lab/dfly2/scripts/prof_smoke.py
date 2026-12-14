import sys, time, torch, os
sys.path.insert(0, '/opt/deepseek-v41/dfly2-data/scripts')
import score_dfly2 as S
torch.set_num_threads(16)
wrap, lm, tn = S.build()
T, P = 400, 330
g = torch.Generator().manual_seed(0)
ids = torch.randint(0, 120000, (T,), generator=g)
from safetensors import safe_open
hidden = []
with safe_open(os.path.join(S.TARGET, 'kp-dense.safetensors'), 'pt') as h:
    for L in S.CAPTURE_LAYERS:
        w = h.get_tensor(f'layers.{L}.attn_norm.weight').float()
        hidden.append((torch.randn(T, 5120, generator=g) * w).to(torch.bfloat16))
final = torch.randn(T, 5120, generator=g).to(torch.bfloat16)
S.score_sample(wrap, lm, tn, ids, hidden, final, P, chunk=64)  # warm
from torch.profiler import profile, ProfilerActivity
with profile(activities=[ProfilerActivity.CPU], record_shapes=True) as p:
    t = time.time(); c = S.score_sample(wrap, lm, tn, ids, hidden, final, P, chunk=64); print('t', time.time() - t, c.shape)
print(p.key_averages(group_by_input_shape=True).table(sort_by="self_cpu_time_total", row_limit=30))
