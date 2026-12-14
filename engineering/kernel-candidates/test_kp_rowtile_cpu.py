"""CPU test of kp_rowtile with a fake kernel module: tiled output equals the untiled output and the wrapper gates correctly."""
import os, sys, types, tempfile
os.environ.update(DSV4_KP_ROWTILE='64', DSV4_KP_ROWTILE_SELFCHECK='2', ARM_OUT=tempfile.mkdtemp())
import torch, kp_rowtile as rt
torch.cuda.is_current_stream_capturing = lambda: False
m = types.ModuleType('fake'); calls = []
class K:
    def apply_weights(self, layer, x, bias=None, **kw):
        calls.append(x.shape[0])
        out = (x.float() @ layer.w.t()).to(torch.bfloat16)
        return out.view(*x.shape[:-1], layer.w.shape[0])
m.Fp8BlockScaledMMLinearKernel = K; m._use_bf16_fast_path = lambda layer: True
rt.install_module(m)
layer = types.SimpleNamespace(w=torch.randn(24, 16), _dsv4_bf16_fast_scales_kn=1)
k = K()
x = torch.randn(200, 16).to(torch.bfloat16)
ref = (x.float() @ layer.w.t()).to(torch.bfloat16)
out = k.apply_weights(layer, x)
assert torch.equal(out.view(torch.int16), ref.view(torch.int16)) and calls == [64, 64, 64, 8], calls
calls.clear(); small = torch.randn(40, 16).to(torch.bfloat16)
k.apply_weights(layer, small); assert calls == [40], calls
calls.clear(); k.apply_weights(layer, x.float()); assert calls == [200], calls  # non-BF16 untouched
x3 = torch.randn(2, 100, 16).to(torch.bfloat16); assert k.apply_weights(layer, x3).shape == (2, 100, 24)
print('kp_rowtile cpu ok', rt._state)
