"""Pinned timing-only repeat of the fully-qualified additive tail policy."""
import hashlib
from pathlib import Path

path=Path(__file__).resolve().parent/"prefill_bracket_window.py"
if hashlib.sha256(path.read_bytes()).hexdigest()!="d9041df95ff510743196df3348d67698dbbd497d71e99fdbe5850771a308b8bb":
    raise RuntimeError("Matched bracket lifecycle changed")
source=path.read_text()
source=source.replace("dense-2d-hook","dense-2d-tail-hook")
source=source.replace("dense-2d-tail-hook/dense_2d_hook.py","dense-2d-tail-hook/dense_tail_hook.py")
source=source.replace("dense-2d-policy.json","dense-2d-tail-policy.json")
source=source.replace('"prefill_bracket_window.py",',
    '"prefill_tail_bracket35.py", "prefill_bracket_window.py", "dense-2d-hook/dense_2d_hook.py",')
old='or x["mismatches"] for x in proof2d'
new='or x["policy_sha256"]!="3fdf7cc14415bd6b7c95b620f82d0142c010782e756730118603e128c24f5ba6" or x["mismatches"] for x in proof2d'
if source.count(old)!=1:
    raise RuntimeError("Tail repeat installation proof mismatch")
source=source.replace(old,new)
old='        print("CANDIDATE_TESTS_COMPLETED", flush=True)'
new='''        tail_stats=[json.loads(p.read_text()) for p in OUT.glob("dense-2d-*.json")]
        active_tail=[row for row in tail_stats if row["selected"] and row["checked"]]
        if len(active_tail)!=4 or any(row["mismatches"] or row["policy_sha256"]!="3fdf7cc14415bd6b7c95b620f82d0142c010782e756730118603e128c24f5ba6" or not any(key.startswith("126x") and count for key,count in row["counts"].items()) for row in active_tail):
            raise RuntimeError("Repeated tail policy actual-input proof failed")
        (OUT/"dense-tail-repeat-proof.json").write_text(json.dumps(active_tail,indent=2))
        print("CANDIDATE_TESTS_COMPLETED", flush=True)'''
needle='generated = ROOT / (options.tag + "-controller.py")'
if source.count(needle)!=1:
    raise RuntimeError("Tail repeat final proof insertion mismatch")
insertion="source=source.replace("+repr(old)+","+repr(new)+")\n"
source=source.replace(needle,insertion+needle)
source=source.replace('gates="Repeat numerical/performance gates; omit already-qualified native200K/capacity/tools from timing repetition"',
    'gates="Additive tail repeat: same phase order, original HC-head policy; full native/capacity/tools already passed A33"')
exec(compile(source,str(path),"exec"),dict(__file__=str(path),__name__="__main__"))
