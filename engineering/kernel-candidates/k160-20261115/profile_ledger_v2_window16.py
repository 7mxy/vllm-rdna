"""Preserve A28; fix client import and reduce event pressure without repeating census."""
import hashlib
from pathlib import Path

path=Path(__file__).resolve().parent/"profile_ledger_window16.py"
if hashlib.sha256(path.read_bytes()).hexdigest()!="9eca9285cb34185f5e0298afe62571d52bf528abe2eb7758b063c7afefae7e83":
    raise RuntimeError("Original profile lifecycle changed")
source=path.read_text()
changes=[
    ('str(ROOT / "profile-hook")','str(ROOT / "profile-v2-hook")'),
    ('profile_requests16.py','profile_requests_v2_16.py'),
    ('DSV4_KP_CENSUS16=1','DSV4_KP_CENSUS16=0'),
    ('"profile_ledger_window16.py", "profile_requests_v2_16.py",',
     '"profile_ledger_v2_window16.py", "profile-v2-hook/sitecustomize.py", "bounded_profile_v2_16.py", "matched_helpers16.py", "profile_requests16.py", "profile_ledger_window16.py", "profile_requests_v2_16.py",'),
    ('spans_per_step=1024,replay_groups=128','spans_per_step=128,replay_groups=32'),
    ('census_captures_per_worker=32','census_captures_per_worker=0'),
]
for old,new in changes:
    expected=2 if old=="profile_requests16.py" else 1
    if source.count(old)!=expected:
        raise RuntimeError("Low-event profile derivation mismatch: "+old)
    source=source.replace(old,new)
exec(compile(source,str(path),"exec"),dict(__file__=str(path),__name__="__main__"))
