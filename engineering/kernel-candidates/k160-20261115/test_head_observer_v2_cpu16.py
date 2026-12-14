"""Repeat original preservation checks and test the low-rank Markov shape."""
from pathlib import Path

path=Path(__file__).resolve().parent/"test_head_observer_cpu16.py"
source=path.read_text().replace('lp-observer-v3-hook/head_observer.py','lp-observer-v4-hook/head_observer_v2.py')
old='    assert getattr(LogitsProcessor._apply_head,"_kp_lmhead_seq")'
new='''    small=hidden[:,:128].contiguous()
    small_head=types.SimpleNamespace(weight=head.weight[:,:128].contiguous())
    assert torch.equal(obj._apply_head(small_head,small,None),small@small_head.weight.T)
    assert len(calls)==4
    assert getattr(LogitsProcessor._apply_head,"_kp_lmhead_seq")'''
if source.count(old)!=1:
    raise RuntimeError("CPU test derivation mismatch")
source=source.replace(old,new).replace('TEST-HEAD-OBSERVER-CPU-20261116.json','TEST-HEAD-OBSERVER-V2-CPU-20261116.json')
source=source.replace('default_off=True,','default_off=True,markov_shape_supported=True,')
exec(compile(source,str(path),"exec"),dict(__file__=str(path),__name__="__main__"))
