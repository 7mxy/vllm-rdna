"""CPU regression: target-prefill row must not leak into a one-row DSpark draft."""
from pathlib import Path

path=Path(__file__).resolve().parent/"test_layer_observer_cpu16.py"
source=path.read_text().replace('layer-observer-hook/layer_observer.py','layer-observer-v3-hook/layer_observer_v3.py')
old='with tempfile.TemporaryDirectory(dir="/tmp/kilo") as directory:'
new='''class DeepseekV4Model:
    def forward(self,x,positions):
        return DeepseekV4DecoderLayer().forward(x,positions)


with tempfile.TemporaryDirectory(dir="/tmp/kilo") as directory:'''
assert source.count(old)==1
source=source.replace(old,new)
source=source.replace('types.SimpleNamespace(DeepseekV4DecoderLayer=DeepseekV4DecoderLayer)',
    'types.SimpleNamespace(DeepseekV4DecoderLayer=DeepseekV4DecoderLayer,DeepseekV4Model=DeepseekV4Model)')
old='    assert module._state["records"]==4 and counts==dict(forward=4,stage=8)'
new='''    assert module._state["records"]==4 and counts==dict(forward=4,stage=8)
    control.write_text("focus-r2")
    assert torch.equal(DeepseekV4Model().forward(value,positions),value+1)
    assert module._state["records"]==6 and not module._state["active"]
    draft=DeepseekV4DecoderLayer()
    draft.layer_idx=43
    assert torch.equal(draft.forward(value[:1],torch.tensor([130843])),value[:1]+1)
    assert module._state["records"]==6 and not module._state["active"]'''
assert source.count(old)==1
source=source.replace(old,new).replace('stat().st_size==131072','stat().st_size==196608')
source=source.replace('TEST-LAYER-OBSERVER-CPU-20261116.json','TEST-LAYER-OBSERVER-V3-CPU-20261116.json')
source=source.replace('gpu_initialised=False','target_to_draft_scope_cleared=True,gpu_initialised=False')
exec(compile(source,str(path),"exec"),dict(__file__=str(path),__name__="__main__"))
