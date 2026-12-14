"""Pinned baseline bracket plus an actual four-worker no-experimental-flags proof."""
import hashlib
from pathlib import Path

path=Path(__file__).resolve().parent/"prefill_bracket_window.py"
if hashlib.sha256(path.read_bytes()).hexdigest()!="d9041df95ff510743196df3348d67698dbbd497d71e99fdbe5850771a308b8bb":
    raise RuntimeError("Qualified bracket generator changed")
source=path.read_text()
source=source.replace('"prefill_bracket_window.py",','"bare_production_retry17.py", "bare_production_bracket36.py", "prefill_bracket_window.py", "test_worker_title_env17.py",')
needle='generated = ROOT / (options.tag + "-controller.py")'
health='        print("CANDIDATE_HEALTH 200", flush=True)'
proof='''
        bare_workers=[p for p in psutil.Process(server.pid).children(recursive=True) if p.name().startswith("VLLM::Worker_TP")]
        bare_proofs=[]
        required_flags=("DSV4_KP_MM_REGISTER","DSV4_KP_DENSE_2D","DSV4_HC_HEAD_DETERMINISTIC","DSV4_KP_POST_CAPTURE_EMPTY_CACHE","DSV4_KP_PROFILE16","DSV4_KP_LEDGER16","DSV4_KP_CENSUS16","DSV4_LP_OBSERVER")
        for worker in bare_workers:
            observed_environment=worker.environ()
            bare_proofs.append(dict(pid=worker.pid,environment_key_count=len(observed_environment),
                spt_noenv=observed_environment.get("SPT_NOENV"),
                missing_flags=[key for key in required_flags if key not in observed_environment],
                flags={key:observed_environment.get(key) for key in required_flags}))
        (OUT/"bare-production-worker-proof.json").write_text(json.dumps(bare_proofs,indent=2))
        if any(row["missing_flags"] or row["spt_noenv"]!="1" for row in bare_proofs):
            raise RuntimeError("Worker flag visibility unavailable; retain unknown values and refuse measurement")
        if len(bare_proofs)!=4 or any(row["flags"]["DSV4_KP_MM_REGISTER"]!="1" or any(value!="0" for key,value in row["flags"].items() if key!="DSV4_KP_MM_REGISTER") for row in bare_proofs):
            raise RuntimeError("Current-production bare J36 baseline worker flags not matched")
        (OUT/"bare-production-worker-proof.json").write_text(json.dumps(bare_proofs,indent=2))'''
if source.count(needle)!=1:
    raise RuntimeError("Bare-control health proof insertion mismatch")
insertion="if options.arm!='baseline': raise RuntimeError('Bare production control requires baseline arm')\n"
insertion+="source=source.replace("+repr(health)+","+repr(health+proof)+")\n"
source=source.replace(needle,insertion+needle)
if source.count('\ncompile(source, str(generated), "exec")\n')!=1: raise RuntimeError('CPU render point missing')
source=source.replace('\ncompile(source, str(generated), "exec")\n','\ncompile(source, str(generated), "exec")\nif os.environ.get("DSV4_BASELINE_CPU_RENDER")=="1":\n    (ROOT/"A36-RETRY-CPU-RENDER-20261117.py").write_text(source)\n')
exec(compile(source,str(path),"exec"),dict(__file__=str(path),__name__="__main__"))
