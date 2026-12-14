"""A36 retry, preserving original assertions and all failed A36 artifacts.

SPT_NOENV is supplied by the private systemd unit before Python startup. Store
observable proof before the unchanged guard; missing values remain unknown.
"""
import hashlib
import os
from pathlib import Path

ROOT=Path(__file__).resolve().parent
path=ROOT/"bare_production_bracket36.py"
if hashlib.sha256(path.read_bytes()).hexdigest()!="c6eda1cd88b46c17ec9e78c2e10ed5b6298ffd22a7c7baa908e6fdf5ab5ffeab":
    raise RuntimeError("Preserved A36 generator changed")
source=path.read_text()
old='        bare_proofs=[dict(pid=p.pid,flags={key:p.environ().get(key,"0") for key in ("DSV4_KP_MM_REGISTER","DSV4_KP_DENSE_2D","DSV4_HC_HEAD_DETERMINISTIC","DSV4_KP_POST_CAPTURE_EMPTY_CACHE","DSV4_KP_PROFILE16","DSV4_KP_LEDGER16","DSV4_KP_CENSUS16","DSV4_LP_OBSERVER")}) for p in bare_workers]'
new='''        bare_proofs=[]
        required_flags=("DSV4_KP_MM_REGISTER","DSV4_KP_DENSE_2D","DSV4_HC_HEAD_DETERMINISTIC","DSV4_KP_POST_CAPTURE_EMPTY_CACHE","DSV4_KP_PROFILE16","DSV4_KP_LEDGER16","DSV4_KP_CENSUS16","DSV4_LP_OBSERVER")
        for worker in bare_workers:
            observed_environment=worker.environ()
            bare_proofs.append(dict(pid=worker.pid,environment_key_count=len(observed_environment),
                spt_noenv=observed_environment.get("SPT_NOENV"),
                missing_flags=[key for key in required_flags if key not in observed_environment],
                flags={key:observed_environment.get(key) for key in required_flags}))
        (OUT/"bare-production-worker-proof.json").write_text(json.dumps(bare_proofs,indent=2))
        if any(row["missing_flags"] or row["spt_noenv"]!="1" for row in bare_proofs):
            raise RuntimeError("Worker flag visibility unavailable; retain unknown values and refuse measurement")'''
if source.count(old)!=1:
    raise RuntimeError("A36 proof visibility derivation mismatch")
source=source.replace(old,new)
source=source.replace('"bare_production_bracket36.py", "prefill_bracket_window.py",',
    '"bare_production_retry17.py", "bare_production_bracket36.py", "prefill_bracket_window.py", "test_worker_title_env17.py",')
needle='exec(compile(source,str(path),"exec"),dict(__file__=str(path),__name__="__main__"))'
render_point='\ncompile(source, str(generated), "exec")\n'
render_extra='''
compile(source, str(generated), "exec")
if os.environ.get("DSV4_BASELINE_CPU_RENDER")=="1":
    (ROOT/"A36-RETRY-CPU-RENDER-20261117.py").write_text(source)
'''
if source.count(needle)!=1:
    raise RuntimeError("A36 CPU render insertion mismatch")
insertion="if source.count("+repr(render_point)+")!=1: raise RuntimeError('CPU render point missing')\n"
insertion+="source=source.replace("+repr(render_point)+","+repr(render_extra)+")\n"
source=source.replace(needle,insertion+needle)
if os.environ.get("DSV4_BASELINE_CPU_RENDER")=="1":
    debug=ROOT/("A36-RETRY-CPU-GENERATOR-"+hashlib.sha256(source.encode()).hexdigest()[:12]+".py")
    if not debug.exists():
        debug.write_text(source)
exec(compile(source,str(path),"exec"),dict(__file__=str(path),__name__="__main__"))
