"""Run a no-site/no-Torch CPU stub through the exact launcher env-i whitelist."""
import ast
import json
import os
from pathlib import Path
import subprocess
import sys
import sysconfig
from launcher_environment17 import environment_command,prepare_launcher_environment,VALUES

ROOT=Path(__file__).resolve().parent
original=(ROOT/"register-a37/candidate-launcher.sh").read_text()
fixed,proof=prepare_launcher_environment(original)
flags=("DSV4_KP_MM_REGISTER",)+tuple(name for name in VALUES if name!="SPT_NOENV")
code='''import sys,json,os
sys.path.insert(0,sys.argv[1])
import psutil,setproctitle
flags=json.loads(sys.argv[2])
setproctitle.setproctitle("VLLM::Worker_TP0_EP0")
observed=psutil.Process().environ()
print(json.dumps(dict(proc_key_count=len(observed),spt_noenv=observed.get("SPT_NOENV"),
    proc_flags={key:observed.get(key) for key in flags},runtime_flags={key:os.environ.get(key) for key in flags},
    torch_imported="torch" in sys.modules)))'''
cases=[]
for name,source,negative in (("unit-only-settings-discarded",original,False),("actual-exec-whitelist-fixed",fixed,False),("enabled-experiment-negative",fixed,True)):
    assignments,_=environment_command(source)
    if negative:
        assignments=["DSV4_HC_HEAD_DETERMINISTIC=1" if item.startswith("DSV4_HC_HEAD_DETERMINISTIC=") else item for item in assignments]
    env=dict(os.environ,SPT_NOENV="1",**{key:"0" for key in flags if key!="DSV4_KP_MM_REGISTER"})
    # -S prevents the real model's sitecustomize from executing. CUDA visibility
    # overrides are for this CPU stub only and never enter the model launcher.
    command=["/usr/bin/env","-i",*assignments,"HIP_VISIBLE_DEVICES=-1","ROCR_VISIBLE_DEVICES=-1","CUDA_VISIBLE_DEVICES=-1",
        sys.executable,"-S","-B","-c",code,sysconfig.get_paths()["purelib"],json.dumps(flags)]
    child=subprocess.run(command,env=env,check=True,capture_output=True,text=True,timeout=20)
    row=json.loads(child.stdout)
    row["case"]=name
    row["valid_baseline"]=row["spt_noenv"]=="1" and row["proc_flags"]["DSV4_KP_MM_REGISTER"]=="1" and all(value=="0" for key,value in row["proc_flags"].items() if key!="DSV4_KP_MM_REGISTER")
    assert not row["torch_imported"]
    cases.append(row)
assert cases[0]["proc_key_count"]==0 and not cases[0]["valid_baseline"]
assert cases[1]["valid_baseline"]
assert not cases[2]["valid_baseline"] and cases[2]["proc_flags"]["DSV4_HC_HEAD_DETERMINISTIC"]=="1"
try:
    prepare_launcher_environment(fixed.replace("DSV4_HC_HEAD_DETERMINISTIC=0","DSV4_HC_HEAD_DETERMINISTIC=1"))
except RuntimeError:
    pass
else:
    raise AssertionError("Helper masked an enabled experiment")
report=dict(passed=True,exact_sanitized_exec_boundary_tested=True,model_arguments_unchanged=proof["executable_and_model_arguments_unchanged"],
    existing_assignments_unchanged=proof["all_existing_assignments_preserved"],cases=cases,
    production_files_modified=False,gpu_context_created=False,site_disabled_for_cpu_stub=True)
with (ROOT/"A36-ENV-I-WHITELIST-CPU-REGRESSION-20261117.json").open("x") as stream:
    json.dump(report,stream,indent=2)
print(json.dumps(report))
