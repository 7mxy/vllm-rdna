"""Pinned observer adaptation for the active GPU-runner Triton logprob path."""
import hashlib
from pathlib import Path

path=Path(__file__).resolve().parents[1]/"lp-observer-hook/lp_observer.py"
if hashlib.sha256(path.read_bytes()).hexdigest()!="f9fc732ff7eb0b6d38a11e7be96e49eab269267dbcc894636090c4d2133c7959":
    raise RuntimeError("Observer reference changed")
source=path.read_text()
changes=[
    ('MODULE="vllm.v1.sample.sampler"','MODULE="vllm.v1.worker.gpu.sample.logprob"'),
    ('    cls=module.Sampler\n    original=cls.compute_logprobs','    original=module.compute_token_logprobs'),
    ('def observed(logits):','def observed(logits,token_ids):'),
    ('        result=original(logits)',
     '        pre_cpu=None\n        if (out/"logprob-observer-control.txt").exists() and _calls<1024:\n            pre_cpu=logits.detach().cpu().contiguous()\n        result=original(logits,token_ids)'),
    ('repeat=original(logits)','repeat=original(logits,token_ids)'),
    ('        rows=[]','        token_cpu=token_ids.detach().cpu().contiguous()\n        rows=[]'),
    ('            key=hashlib.sha256(raw).hexdigest()',
     '            raw_sha=hashlib.sha256(raw).hexdigest()\n            ids_bytes=token_cpu[index].view(torch.uint8).numpy().tobytes()\n            key=raw_sha+":"+hashlib.sha256(ids_bytes).hexdigest()'),
    ('item=dict(row=index,input_sha256=key,',
     'item=dict(row=index,input_sha256=raw_sha,input_before_sha256=hashlib.sha256(pre_cpu[index].view(torch.uint8).numpy().tobytes()).hexdigest(),input_unchanged=raw==pre_cpu[index].view(torch.uint8).numpy().tobytes(),token_ids=token_cpu[index].tolist(),'),
    ('    cls.compute_logprobs=staticmethod(observed)','    module.compute_token_logprobs=observed'),
]
for old,new in changes:
    if source.count(old)!=1:
        raise RuntimeError("Active-runner observer derivation mismatch: "+old)
    source=source.replace(old,new)
exec(compile(source,__file__,"exec"),globals())
