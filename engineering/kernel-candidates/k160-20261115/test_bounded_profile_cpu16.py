"""CPU-only event-budget, replay-order, census and allocator-pool accounting tests."""
import ast
import json
import os
from pathlib import Path
import tempfile
import types

import bounded_profile16 as profile
import profile_support16 as support

ROOT=Path(__file__).resolve().parent
assert profile.FLAG=="DSV4_KP_PROFILE16" and profile.FLUSH_STEPS==1
with tempfile.TemporaryDirectory(dir="/tmp/kilo") as directory:
    os.environ["ARM_OUT"]=directory
    control=Path(directory)/"profile-control.json"
    control.write_text(json.dumps(dict(label="cpu",skip=1,limit=2)))
    args=(types.SimpleNamespace(total_num_scheduled_tokens=4),)
    assert [profile._admit(args,{}) for _ in range(5)]==[False,True,True,False,False]
    assert profile._s["admitted_total"]==2
    control.unlink()
    assert not profile._admit(args,{})
    events=[]
    old_event=profile._event
    profile._event=lambda:events.append(len(events)) or events[-1]
    profile._s["step"]=dict(replays=[],spans=[])
    order=[]
    segments=[lambda index=index:order.append(index) for index in range(300)]
    profile._replay(types.SimpleNamespace(segments=segments,num_graphs=0,num_eager_breaks=300))
    assert order==list(range(300))
    assert len(profile._s["step"]["replays"][0])<=129
    profile._s["step"]=dict(spans=[None]*1024)
    called=[]
    wrapped=profile.span("budget",lambda:called.append(1) or 17)
    assert wrapped()==17 and called==[1] and profile._s["spans_omitted"]==1
    profile._s["step"]=None
    profile._event=old_event
    pools=support.pool_summary([
        dict(segment_pool_id=(0,0),total_size=100,allocated_size=60,active_size=80),
        dict(segment_pool_id=(2,3),total_size=200,allocated_size=40,active_size=50),
        dict(total_size=10,allocated_size=0,active_size=0)])
    assert pools["(0, 0)"]["reserved_bytes"]==100 and pools["(2, 3)"]["kind"]=="graph-private"
    assert pools["unclassified"]["reserved_bytes"]==10
    import torch
    assert not torch.cuda.is_initialized()
    os.environ["DSV4_KP_CENSUS16"]="1"
    os.environ.pop("DSV4_KP_LEDGER16",None)
    class Capture:
        runnable=lambda:None
        def _capture(self,entry,args,kwargs):
            entry.capture=types.SimpleNamespace(segments=[None])
            return torch.mm(args[0],args[1])
    support.install_capture_census(types.SimpleNamespace(BreakableCUDAGraphWrapper=Capture))
    a=torch.tensor([[1.,2.]])
    b=torch.tensor([[3.],[4.]])
    entry=types.SimpleNamespace(batch_descriptor=types.SimpleNamespace(num_tokens=1,num_reqs=1),capture=None)
    result=Capture()._capture(entry,(a,b),{})
    assert torch.equal(result,torch.tensor([[11.]]))
    census=json.loads(next(Path(directory).glob("dispatch-census-*.json")).read_text())
    assert census["num_tokens"]==1 and any(row["name"]=="aten.mm.default" and row["count"]==1 for row in census["ops"])
    assert all(isinstance(value,str) for row in census["ops"] for value in row["inputs"])
    assert not torch.cuda.is_initialized()
for name in ("profile_ledger_window16.py","profile_requests16.py","profile_support16.py","bounded_profile16.py"):
    ast.parse((ROOT/name).read_text())
with (ROOT/"TEST-BOUNDED-PROFILE-CPU-20261116.json").open("x") as stream:
    json.dump(dict(passed=True,replay_order_preserved=True,max_replay_event_marks=129,
        span_budget_passthrough=True,census_original_result_exact=True,census_tensor_references_retained=False,
        allocator_pool_views_not_double_counted=True,gpu_initialised=False),stream,indent=2)
print("BOUNDED_PROFILE_CPU passed; no GPU initialisation")
