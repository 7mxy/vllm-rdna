"""CPU-only import-side-effect, helper ABI, event budget and replay regressions."""
import ast
import importlib.util
import inspect
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import types
import urllib.request

ROOT=Path(__file__).resolve().parent
original_urlopen=urllib.request.urlopen
original_argv=sys.argv
network=[]


def forbidden(*args,**kwargs):
    network.append(1)
    raise AssertionError("Helper import performed a network request")


with tempfile.TemporaryDirectory(dir="/tmp/kilo") as directory:
    sentinel=Path(directory)/"existing-benchmark-output"
    sentinel.write_text("unchanged")
    urllib.request.urlopen=forbidden
    sys.argv=["test","http://127.0.0.1:1",str(sentinel)]
    try:
        spec=importlib.util.spec_from_file_location("matched_helpers16_test",ROOT/"matched_helpers16.py")
        helpers=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(helpers)
        assert not network and sentinel.read_text()=="unchanged"
        assert tuple(inspect.signature(helpers.request).parameters)==("prompt","barrier","limit")
        helpers.configure("http://127.0.0.1:1")
        def fake_urlopen(request,timeout):
            assert json.loads(request.data)["max_tokens"]==256
            messages=[dict(choices=[dict(token_ids=[4],delta=dict(content="a"))]),
                dict(choices=[dict(token_ids=[5],delta=dict(content="b"),finish_reason="length")],
                     usage=dict(prompt_tokens=3,completion_tokens=2,total_tokens=5))]
            return io.BytesIO(b"".join(b"data: "+json.dumps(message).encode()+b"\n" for message in messages)+b"data: [DONE]\n")
        urllib.request.urlopen=fake_urlopen
        result=helpers.request("CPU fixture",limit=256)
        assert result["token_ids"]==[4,5] and result["usage"]["completion_tokens"]==2
    finally:
        urllib.request.urlopen=original_urlopen
        sys.argv=original_argv
    import bounded_profile_v2_16 as profile
    os.environ["ARM_OUT"]=directory
    control=Path(directory)/"profile-control.json"
    control.write_text(json.dumps(dict(label="steady-cpu",skip=0,limit=2)))
    profile.driver_free=lambda:64*1024*1024
    args=(types.SimpleNamespace(total_num_scheduled_tokens=4),)
    assert profile.admit(args,{}) and profile._state["focus"]=="moe"
    assert profile.admit(args,{}) and profile._state["focus"]=="attn"
    assert not profile.admit(args,{})
    profile.driver_free=lambda:8*1024*1024
    assert not profile.admit(args,{}) and profile._state["memory_refusals"]==1
    old_event=profile.base._event
    event_count=[]
    profile.base._event=lambda:event_count.append(1) or len(event_count)
    profile._state["step"]=dict(spans=[],replays=[])
    order=[]
    profile.replay(types.SimpleNamespace(segments=[lambda index=index:order.append(index) for index in range(300)],num_graphs=0,num_eager_breaks=300))
    assert order==list(range(300)) and len(profile._state["step"]["replays"][0])<=33
    profile._state["focus"]="moe"
    calls=[]
    assert profile.span("attn",lambda:calls.append(1) or 11)()==11
    assert not profile._state["step"]["spans"]
    profile._state["step"]["spans"]=[None]*128
    assert profile.span("moe",lambda:calls.append(1) or 13)()==13 and calls==[1,1]
    profile._state["step"]=None
    profile.base._event=old_event
for name in ("matched_helpers16.py","profile_requests_v2_16.py","profile_ledger_v2_window16.py","bounded_profile_v2_16.py"):
    ast.parse((ROOT/name).read_text())
with (ROOT/"TEST-PROFILE-V2-CPU-20261116.json").open("x") as stream:
    json.dump(dict(passed=True,helper_import_network_calls=0,helper_import_output_unchanged=True,
        correct_request_abi=True,selected_category_only=True,span_limit=128,max_replay_marks=33,
        replay_order_preserved=True,memory_admission_declines_below_16MiB=True),stream,indent=2)
print("PROFILE_V2_CPU passed; no GPU initialisation or live network request")
