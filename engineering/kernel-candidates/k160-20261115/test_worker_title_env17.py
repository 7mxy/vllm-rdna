"""CPU reproduction of A36's unchanged guard under vLLM-style process titles."""
import ast
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parent
flags=("DSV4_KP_MM_REGISTER","DSV4_KP_DENSE_2D","DSV4_HC_HEAD_DETERMINISTIC","DSV4_KP_POST_CAPTURE_EMPTY_CACHE",
       "DSV4_KP_PROFILE16","DSV4_KP_LEDGER16","DSV4_KP_CENSUS16","DSV4_LP_OBSERVER")
tree=ast.parse((ROOT/"register-a36-controller.py").read_text())
guards=[]
for node in ast.walk(tree):
    if isinstance(node,ast.If) and any(isinstance(item,ast.Raise) and isinstance(item.exc,ast.Call) and item.exc.args and
        isinstance(item.exc.args[0],ast.Constant) and item.exc.args[0].value=="Current-production bare J36 baseline worker flags not matched" for item in node.body):
        guards.append(node.test)
if len(guards)!=1:
    raise RuntimeError("Expected one preserved A36 flag assertion")
guard=compile(ast.Expression(body=guards[0]),"<unchanged-A36-guard>","eval")
code='''import json,os,sys,psutil,setproctitle
flags=json.loads(sys.argv[1])
before=psutil.Process().environ()
setproctitle.setproctitle("VLLM::Worker_TP0_EP0")
after=psutil.Process().environ()
print(json.dumps(dict(before_count=len(before),after_count=len(after),
    before_flags={key:before.get(key) for key in flags},
    proc_flags={key:after.get(key) for key in flags},
    runtime_flags={key:os.environ.get(key) for key in flags},
    process_name=psutil.Process().name(),torch_imported="torch" in sys.modules)))'''
records=[]
for name,preserve,bad in (("default-title",False,False),("preserved-environment",True,False),("experimental-flag-negative",True,True)):
    env=dict(os.environ)
    env.pop("SPT_NOENV",None)
    env.update({key:"0" for key in flags})
    env["DSV4_KP_MM_REGISTER"]="1"
    if preserve:
        env["SPT_NOENV"]="1"
    if bad:
        env["DSV4_HC_HEAD_DETERMINISTIC"]="1"
    result=subprocess.run([sys.executable,"-B","-c",code,json.dumps(flags)],env=env,capture_output=True,text=True,check=True,timeout=20)
    record=json.loads(result.stdout)
    record["case"]=name
    proof=[dict(pid=index,flags={key:record["proc_flags"].get(key) or "0" for key in flags}) for index in range(4)]
    record["unchanged_guard_rejects"]=bool(eval(guard,dict(bare_proofs=proof)))
    assert not record["torch_imported"]
    assert record["runtime_flags"]["DSV4_KP_MM_REGISTER"]=="1"
    records.append(record)
assert records[0]["after_count"]==0 and records[0]["unchanged_guard_rejects"]
assert records[1]["proc_flags"]["DSV4_KP_MM_REGISTER"]=="1" and not records[1]["unchanged_guard_rejects"]
assert records[2]["unchanged_guard_rejects"]
report=dict(passed=True,cpu_only=True,gpu_context_created=False,original_assertion_unchanged=True,cases=records,
    conclusion="setproctitle clears the original proc-environ region while live os.environ retains settings. SPT_NOENV=1 before Python startup preserves proc visibility and keeps the original positive/negative assertion effective.")
with (ROOT/"A36-WORKER-TITLE-ENV-CPU-REGRESSION-20261117.json").open("x") as stream:
    json.dump(report,stream,indent=2)
print(json.dumps(report))
