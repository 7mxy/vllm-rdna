"""Pinned baseline bracket plus an actual four-worker no-experimental-flags proof."""
import hashlib
from pathlib import Path

path=Path(__file__).resolve().parent/"prefill_bracket_window.py"
if hashlib.sha256(path.read_bytes()).hexdigest()!="d9041df95ff510743196df3348d67698dbbd497d71e99fdbe5850771a308b8bb":
    raise RuntimeError("Qualified bracket generator changed")
source=path.read_text()
source=source.replace('"prefill_bracket_window.py",','"bare_production_bracket36.py", "prefill_bracket_window.py",')
needle='generated = ROOT / (options.tag + "-controller.py")'
health='        print("CANDIDATE_HEALTH 200", flush=True)'
proof='''
        bare_workers=[p for p in psutil.Process(server.pid).children(recursive=True) if p.name().startswith("VLLM::Worker_TP")]
        bare_proofs=[dict(pid=p.pid,flags={key:p.environ().get(key,"0") for key in ("DSV4_KP_MM_REGISTER","DSV4_KP_DENSE_2D","DSV4_HC_HEAD_DETERMINISTIC","DSV4_KP_POST_CAPTURE_EMPTY_CACHE","DSV4_KP_PROFILE16","DSV4_KP_LEDGER16","DSV4_KP_CENSUS16","DSV4_LP_OBSERVER")}) for p in bare_workers]
        if len(bare_proofs)!=4 or any(row["flags"]["DSV4_KP_MM_REGISTER"]!="1" or any(value!="0" for key,value in row["flags"].items() if key!="DSV4_KP_MM_REGISTER") for row in bare_proofs):
            raise RuntimeError("Current-production bare J36 baseline worker flags not matched")
        (OUT/"bare-production-worker-proof.json").write_text(json.dumps(bare_proofs,indent=2))'''
if source.count(needle)!=1:
    raise RuntimeError("Bare-control health proof insertion mismatch")
insertion="if options.arm!='baseline': raise RuntimeError('Bare production control requires baseline arm')\n"
insertion+="source=source.replace("+repr(health)+","+repr(health+proof)+")\n"
source=source.replace(needle,insertion+needle)
exec(compile(source,str(path),"exec"),dict(__file__=str(path),__name__="__main__"))
