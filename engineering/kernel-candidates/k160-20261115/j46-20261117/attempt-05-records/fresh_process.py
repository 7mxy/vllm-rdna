"""Four sequential fresh TP4 processes inside ONE supervised maintenance window."""
import copy
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

HERE=Path(__file__).resolve().parent
MUTABLE={"ARM_OUT","DSV4_K160_PROOF_DIR","DSV4_CORRECTNESS_PROOF_DIR","J46_EVIDENCE_DIR","J46_CONTROL","KP_A2A_KEY"}


def validate_plan(plan):
    expected=[(tag,size,profile,steps) for size,tag,steps in ((32768,"prefill32k",[40,41]),(131072,"prefill131k",[220,221])) for profile in (False,True)]
    actual=[(row["case"],row["tokens"],row["profile"],row["steps"]) for row in plan["cells"]]
    if actual!=expected or plan["warmup_tokens"]!=8192 or len({row["name"] for row in plan["cells"]})!=4:
        raise ValueError("Only the four prepared32K/131K fresh-process cells are authorised")
    for salts in plan["cache_salts"].values():
        if salts["warmup"]==salts["measurement"] or any(not isinstance(v,str) or len(v)!=64 or not all(c in "0123456789abcdef" for c in v) for v in salts.values()):
            raise ValueError("Invalid or overlapping warmup/measurement cache namespace")
    return True


def cell_command(template, cell_dir, name):
    command=copy.deepcopy(template)
    env=command["env"]
    env.update(ARM_OUT=str(cell_dir/"evidence"),DSV4_K160_PROOF_DIR=str(cell_dir/"evidence/k160-proofs"),
        DSV4_CORRECTNESS_PROOF_DIR=str(cell_dir/"evidence/proofs"),J46_EVIDENCE_DIR=str(cell_dir/"evidence"),
        J46_CONTROL=str(cell_dir/"control.json"),KP_A2A_KEY="j46-fresh-04-"+name)
    if env.get("VLLM_SERVER_DEV_MODE","0")!="0" or "--api-key" in command["argv"]:
        raise RuntimeError("Development APIs/authentication configuration must not change")
    return command


def peers():
    group=Path("/proc/self/cgroup").read_text().strip().split("::",1)[1]
    if not group.endswith("/j46-profile.service"):
        raise RuntimeError("Cleanup refuses an unsupervised/foreign cgroup")
    result=[]
    for path in Path("/proc").iterdir():
        if not path.name.isdigit() or int(path.name)==os.getpid(): continue
        try:
            cg=(path/"cgroup").read_text().strip().split("::",1)[1]
            fields=(path/"stat").read_text().rsplit(")",1)[1].split()
            if fields[0]!="Z" and (cg==group or cg.startswith(group+"/")):
                result.append((int(path.name),int(fields[19]),cg))
        except (OSError,ValueError,IndexError): pass
    return result


def signal_owned(rows, sig):
    for pid,ticks,group in rows:
        path=Path("/proc")/str(pid)
        try:
            current=(path/"stat").read_text().rsplit(")",1)[1].split()
            cg=(path/"cgroup").read_text().strip().split("::",1)[1]
            if int(current[19])==ticks and cg==group: os.kill(pid,sig)
        except (ProcessLookupError,FileNotFoundError): pass


def stop_cell(server, driver):
    # No foreign PID kill, no namespace-wide pkill, no overlap of model instances.
    if server.poll() is None:
        server.terminate()
        try: server.wait(timeout=15)
        except subprocess.TimeoutExpired: pass
    signal_owned(peers(),signal.SIGTERM)
    deadline=time.monotonic()+10
    while peers() and time.monotonic()<deadline: time.sleep(.25)
    signal_owned(peers(),signal.SIGKILL)
    try: server.wait(timeout=5)
    except subprocess.TimeoutExpired: raise RuntimeError("Owned API process did not exit")
    deadline=time.monotonic()+30
    while time.monotonic()<deadline:
        clients=list(Path("/sys/class/kfd/kfd/proc").iterdir())
        if not clients and all(gpu["driver_used_bytes"]<=128*1024**2 for gpu in driver.snapshot()["gpus"]):
            return dict(all_KFD_clients_drained=True,driver_memory=driver.snapshot())
        time.sleep(.5)
    raise RuntimeError("GPU ownership/memory did not drain; refusing next model")


def run(plan, template, out, d, atomic, wait_runtime, driver):
    import request_case as client
    from passive import workers, Sampler
    validate_plan(plan)
    results={}
    identities=[]
    warmups={}
    sampler=Sampler(out,driver).start()
    try:
        for cell in plan["cells"]:
            if list(Path("/sys/class/kfd/kfd/proc").iterdir()):
                raise RuntimeError("GPU owner remains before fresh-process cell")
            directory=out/"cells"/cell["name"]
            (directory/"evidence").mkdir(parents=True)
            command=cell_command(template,directory,cell["name"])
            path=directory/"runtime-command.json"
            atomic(path,command)
            server=None;log_drain=None
            try:
                from bounded_log import BoundedLog
                server=subprocess.Popen([sys.executable,"-B",str(HERE/"launch_runtime.py"),str(path)],
                    stdout=subprocess.PIPE,stderr=subprocess.STDOUT,start_new_session=True)
                log_drain=BoundedLog(server.stdout,directory/"server.log").start()
                atomic(directory/"api-process.json",dict(pid=server.pid,case=cell))
                wait_runtime(server)
                import ipc_safety
                socket_audit=ipc_safety.inspect_live(command["env"])
                socket_audit["scope"]="All attempt-owned socket directory entries; not per-socket liveness"
                atomic(directory/"ipc-sockets.json",socket_audit)
                audit=client.audit_server()
                atomic(directory/"api-preflight.json",audit)
                initial=client.idle_metrics()
                if any(initial[k]!=0 for k in ("queries","hits","external_hits","preemptions")):
                    raise RuntimeError("Fresh process already served a cached/user request")
                owned=workers()
                proof=d.workers.validate(d.workers.snapshot(directory/"evidence/k160-proofs",owned),d.workers.policy_keys())
                atomic(directory/"worker-activation.json",proof)
                keys={(pid,row["start_ticks"]) for pid,row in owned.items()}
                if any(keys & old for old in identities): raise RuntimeError("Workers were reused across fresh processes")
                identities.append(keys)
                salts=plan["cache_salts"][cell["case"]]
                warm_ids=client.prompt(plan["warmup_tokens"])
                warm=client.request(warm_ids,cache_salt=salts["warmup"])
                atomic(directory/"warmup.json",warm)
                if cell["case"] in warmups:
                    client.compare(warmups[cell["case"]],warm)
                else: warmups[cell["case"]]=warm
                ids=client.prompt(cell["tokens"])
                def arm():
                    if cell["profile"]:
                        atomic(directory/"control.json",dict(mode="profile",case=cell["case"],steps=cell["steps"],layers=[2,3,42]))
                try:
                    measured=client.request(ids,cache_salt=salts["measurement"],before_send=arm)
                finally:
                    (directory/"control.json").unlink(missing_ok=True)
                atomic(directory/"measurement.json",measured)
                if workers()!=owned: raise RuntimeError("Worker replacement during measurement")
                measured["fresh_process_proof"]=dict(api_pid=server.pid,worker_identities=owned,
                    initially_empty_cache_metrics=initial,warmup_evidence=str(directory/"warmup.json"),
                    independent_from_previous_cells=True,development_apis_enabled=False)
                result=results.setdefault(cell["case"],{})
                result["instrumented" if cell["profile"] else "reference"]=measured
                result.setdefault("cells",{})["profile" if cell["profile"] else "reference"]=str(directory)
                atomic(out/"requests.json",results)  # Preserve before strict comparison can fail.
                if cell["profile"]:
                    result["numerical"]=client.compare(result["reference"],result["instrumented"])
                    result["observer_wall_ratio"]=result["instrumented"]["wall_s"]/result["reference"]["wall_s"]
                    atomic(out/"requests.json",results)
                if sum(p.stat().st_size for p in out.rglob("*") if p.is_file())>512*1024**2:
                    raise RuntimeError("Diagnostic evidence budget exceeded")
            except BaseException as exc:
                atomic(directory/"failure.json",dict(error_type=type(exc).__name__,error=repr(exc),utc=time.time()))
                raise
            finally:
                if server is not None:
                    atomic(directory/"process-cleanup.json",stop_cell(server,driver))
                if log_drain is not None:
                    atomic(directory/"log-summary.json",log_drain.close())
        return results
    finally:
        sampler.stop()
