"""CPU test: the fast path is taken only inside the draft model's compute_logits, never for the target."""
import os, sys, types, tempfile
os.environ.update(DSV4_KP_DRAFT_HEAD='1', ARM_OUT=tempfile.mkdtemp())
import torch, kp_draft_head as d
calls = []
torch.ops.kp_mm_stagger2 = types.SimpleNamespace(mm=lambda x, w, v: (calls.append('fast'), (x.float() @ w.float().t()))[1])
d._load = lambda: None
lp = types.ModuleType('lp')
class LogitsProcessor:
    head_dtype = None
    def _apply_head(self, lm_head, h, bias):
        calls.append('orig'); return h @ lm_head.weight.t()
    def __call__(self, lm_head, h):
        return self._apply_head(lm_head, h, None)
lp.LogitsProcessor = LogitsProcessor
dm = types.ModuleType('dm')
class DSparkDeepseekV4ForCausalLM:
    def __init__(self): self.lp = LogitsProcessor(); self.lm_head = types.SimpleNamespace(weight=torch.randn(8, 4096).to(torch.bfloat16))
    def compute_logits(self, h): return self.lp(self.lm_head, h)
    def compute_draft_logits(self, h): return self.compute_logits(h)
dm.DSparkDeepseekV4ForCausalLM = DSparkDeepseekV4ForCausalLM
d.patch_logits(lp); d.patch_draft(dm)
m = DSparkDeepseekV4ForCausalLM(); h = torch.randn(3, 4096).to(torch.bfloat16)
out = m.compute_draft_logits(h); assert calls == ['fast'] and out.dtype == torch.bfloat16, calls
calls.clear(); LogitsProcessor()(m.lm_head, h); assert calls == ['orig'], calls  # target path untouched
print('kp_draft_head cpu ok', d._state)
