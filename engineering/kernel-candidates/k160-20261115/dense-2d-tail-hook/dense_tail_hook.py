"""Same qualified0037 kernels/dispatch logic; only six measured126-row additions."""
import hashlib
from pathlib import Path

path=Path(__file__).resolve().parents[1]/"dense-2d-hook/dense_2d_hook.py"
if hashlib.sha256(path.read_bytes()).hexdigest()!="59f7514aa25b7b24ddfe330c8715c3dd5cedaadbd2a852279bc7cf37d5f7ba69":
    raise RuntimeError("Qualified dispatch source changed")
source=path.read_text()
if source.count('"dense-2d-policy.json"')!=1:
    raise RuntimeError("Additive policy path derivation mismatch")
source=source.replace('"dense-2d-policy.json"','"dense-2d-tail-policy.json"')
exec(compile(source,str(path),"exec"),globals())
_verify_original=verify_configuration
EXPECTED_POLICY_SHA="3fdf7cc14415bd6b7c95b620f82d0142c010782e756730118603e128c24f5ba6"


def verify_configuration():
    library,policy,sha=_verify_original()
    if sha!=EXPECTED_POLICY_SHA:
        raise RuntimeError("Additive tail policy seal mismatch")
    return library,policy,sha
