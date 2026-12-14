"""Pinned measurement-only profiler with bounded events, control admission and census.

No model arithmetic is changed. Legacy profiler/census flags are not enabled.
Replay order remains exactly `for segment in segments: segment()`.
"""
import hashlib
from pathlib import Path

path=Path(__file__).resolve().parent.parent/"kp_profile.py"
if hashlib.sha256(path.read_bytes()).hexdigest()!="4df808161fdd28d6f6d93dd2b8f95e583c6129c0863e516b3cc0fc96901940a3":
    raise RuntimeError("Profiler reference changed")
source=path.read_text()
source=source.replace("FLAG = 'DSV4_KP_PROFILE'","FLAG = 'DSV4_KP_PROFILE16'")
source=source.replace("FLUSH_STEPS = int(os.environ.get('DSV4_KP_FLUSH_STEPS', '48'))","FLUSH_STEPS = 1")
source=source.replace("FLUSH_EVENTS = 40000","FLUSH_EVENTS = 4096")
source=source.replace("'_kp_profile'","'_kp_profile16'").replace("execute._kp_profile = True","execute._kp_profile16 = True")
old="        e0 = _event()"
new="""        if len(step['spans']) >= 1024:
            _s['spans_omitted'] += 1
            return fn(*args, **kwargs)
        e0 = _event()"""
assert source.count(old)==1
source=source.replace(old,new)
start=source.index("def _replay(self):")
end=source.index("def _begin():",start)
replay='''def _replay(self):
    step = _s['step']
    if step is None:
        for r in self.segments:
            r()
        return
    if len(_s['segment_inventories']) < 64:
        _s['segment_inventories'].append(dict(label=_s.get('label'),segments=len(self.segments),
            graphs=getattr(self,'num_graphs',None),eager_breaks=getattr(self,'num_eager_breaks',None)))
    marks = [(None, _event(), time.perf_counter())]
    stride = max(1, (len(self.segments) + 127) // 128)
    kinds = set()
    first = 0
    for i, r in enumerate(self.segments):
        r()
        kinds.add('graph' if getattr(r, '__self__', None) is not None else 'eager')
        if (i + 1) % stride == 0 or i + 1 == len(self.segments):
            kind = next(iter(kinds)) if len(kinds) == 1 else 'mixed'
            marks.append(('seg%03d-%03d:%s' % (first, i, kind), _event(), time.perf_counter()))
            kinds.clear()
            first = i + 1
    step['replays'].append(marks)


'''
source=source[:start]+replay+source[end:]
old="    if len(_s['pending']) >= FLUSH_STEPS or _s['events'] >= FLUSH_EVENTS:"
source=source.replace(old,"    _s['peak_step_events'] = max(_s['peak_step_events'], _s['events'])\n"+old)
source=source.replace("label = '+'.join(tags)","label = _s.get('label', 'unknown') + ':' + '+'.join(tags)")
source=source.replace("add('replay.' + ('graph' if name.endswith(':graph') else 'eager'),",
    "add('replay.' + ('graph' if name.endswith(':graph') else ('mixed' if name.endswith(':mixed') else 'eager')),")
source=source.replace("json.dump(dict(flushes=_s['flushes'], labels=agg), stream)",
    "json.dump(dict(flushes=_s['flushes'], labels=agg, spans_omitted=_s['spans_omitted'], peak_step_events=_s['peak_step_events'], admitted=dict(_s['admitted']), segment_inventories=_s['segment_inventories'], replay_groups_max=128, segment_timing_kind_heuristic=True, performance_claim=False), stream)")
start=source.index("def install_census(brk):")
end=source.index("def install_module(module):",start)
source=source[:start]+'''def install_census(brk):
    from profile_support16 import install_capture_census
    install_capture_census(brk)


'''+source[end:]
old="if not _s['installed'] or _s['cap'] is None or dummy:"
assert source.count(old)==1
source=source.replace(old,"if not _s['installed'] or _s['cap'] is None or dummy or not _admit(args, kwargs):")
old="    cls.execute_model = execute"
assert source.count(old)==1
source=source.replace(old,old+'''
    from profile_support16 import install_runner_ledger
    install_runner_ledger(cls, _s)
    with open(os.path.join(os.environ['ARM_OUT'], 'bounded-profile-install-%d.json' % os.getpid()), 'w') as stream:
        json.dump(dict(installed=True, event_span_limit=1024, replay_group_limit=128, flush_every_step=True, legacy_tensor_retaining_profiler=False), stream)
''')
exec(compile(source,__file__,"exec"),globals())
_s.update(spans_omitted=0,peak_step_events=0,admitted={},seen_labels={},admitted_total=0,label=None,segment_inventories=[])


def _admit(args,kwargs):
    control=Path(os.environ["ARM_OUT"])/"profile-control.json"
    if not control.exists():
        return False
    scheduled=args[0] if args else kwargs.get("scheduler_output")
    if scheduled is not None and getattr(scheduled,"total_num_scheduled_tokens",1)==0:
        return False
    info=json.loads(control.read_text())
    label=info["label"]
    skip=int(info.get("skip",0))
    limit=int(info.get("limit",4))
    if not isinstance(label,str) or len(label)>80 or not 0<=skip<=64 or not 0<=limit<=8:
        raise RuntimeError("Profile control budget invalid")
    _s["seen_labels"][label]=_s["seen_labels"].get(label,0)+1
    if _s["seen_labels"][label]<=skip or _s["admitted"].get(label,0)>=limit:
        return False
    _s["label"]=label
    _s["admitted"][label]=_s["admitted"].get(label,0)+1
    _s["admitted_total"]+=1
    return True
