"""Preserve A20 and support the observed low-rank DSpark Markov projection."""
import hashlib
from pathlib import Path

path=Path(__file__).resolve().parents[1]/"lp-observer-v3-hook/head_observer.py"
if hashlib.sha256(path.read_bytes()).hexdigest()!="c68f9c297c72a42c2c8d27465828a619cc3eac3a6d06be798a68311ed0a69ad9":
    raise RuntimeError("Head observer reference changed")
source=path.read_text()
changes=[
    ('_calls>=2048','_calls>=4096'),
    ('hidden_states.shape[1]!=4096','not 0<hidden_states.shape[1]<=4096'),
    ('key=(label,id(self))','key=(label,id(self),getattr(lm_head,"weight").data_ptr())'),
    ('len(_first)<8','len(_first)<12'),
    ('record=dict(label=label,','record=dict(projection_role="hidden4096" if hidden_states.shape[1]==4096 else "low_rank_markov_or_other",label=label,'),
]
for old,new in changes:
    if source.count(old)!=1:
        raise RuntimeError("Bounded head observer derivation mismatch")
    source=source.replace(old,new)
exec(compile(source,__file__,"exec"),globals())
