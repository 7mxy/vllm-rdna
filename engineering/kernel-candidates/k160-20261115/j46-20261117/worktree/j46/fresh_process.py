"""Four sequential fresh TP4 processes inside ONE supervised maintenance window."""
import copy
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import importlib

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


def exclusive_current_group():
    group=Path('/proc/self/cgroup').read_text().strip().split('::',1)[1]
    for pid in Path('/sys/class/kfd/kfd/proc').iterdir():
        try: cg=(Path('/proc')/pid.name/'cgroup').read_text().strip().split('::',1)[1]
        except FileNotFoundError: continue
        if not(cg==group or cg.startswith(group+'/')):
            raise RuntimeError('Lost exclusive GPU ownership; never retry/kill a foreign owner')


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


def attribution_records(evidence):
    # Timing records only: CSR snapshots and memory-admission leases share the
    # prefill*-step*-pid* prefix and must not be counted (forward-07 false reject).
    return [json.loads(p.read_text()) for p in sorted(evidence.glob('prefill*-step*-pid*.json'))
            if '-csr' not in p.name and '-admission-' not in p.name]


def run(plan, template, out, d, atomic, wait_runtime, driver):
    import request_case as client
    from passive import workers, Sampler
    validate_plan(plan)
    results={}
    identities=[]
    warmups={}
    forward=bool(plan.get('forward_recovery'))
    if forward:
        from forward_recovery import DiagnosticFailure,classify,wait_for_correction
        atomic(out/'correction-ledger.json',{'memory_accounting':1})  # Existing guard correction is retry1.
    queue=list(plan['cells'])
    if plan.get('reuse_reference32'):
        reused=json.loads(Path(plan['reuse_reference32']).read_text())
        reference=reused['reference']
        reference['fresh_process_proof']['warmup_evidence']=str(Path(reused['source'])/'warmup.json')
        if not reference['cache_proof']['cold_prefix_verified']: raise RuntimeError('Reused reference is not cold')
        original=reused['numerical_command']
        operational=MUTABLE|{'TMPDIR','TMP','TEMP','VLLM_RPC_BASE_PATH','J46_IPC_NONCE'}
        if original['argv']!=template['argv'] or any(value!=template['env'].get(key) for key,value in original['env'].items() if key not in operational):
            raise RuntimeError('Reused reference numerical environment changed')
        results['prefill32k']=dict(reference=reference,cells={'reference':reused['source']},reused_reference=True)
        warmups['prefill32k']=reused['warmup']
        identities.append({(pid,row['start_ticks']) for pid,row in reused['activation']['identities'].items()})
        queue=[cell for cell in queue if not(cell['case']=='prefill32k' and not cell['profile'])]
        atomic(out/'requests.json',results)
    deadline=plan.get('_deadline_monotonic',time.monotonic()+plan.get('main_budget_seconds',2100))
    sampler=Sampler(out,driver).start()
    try:
        while queue:
            cell=queue.pop(0)
            if time.monotonic()>deadline-180: raise TimeoutError('Hard overall maintenance deadline approaching')
            if list(Path("/sys/class/kfd/kfd/proc").iterdir()):
                raise RuntimeError("GPU owner remains before fresh-process cell")
            suffix='-retry'+str(cell['_retry']) if cell.get('_retry') else ''
            directory=out/"cells"/(cell["name"]+suffix)
            (directory/"evidence").mkdir(parents=True)
            command=cell_command(template,directory,cell["name"]+suffix)
            path=directory/"runtime-command.json"
            atomic(path,command)
            server=None;log_drain=None;problem=None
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
                if forward: exclusive_current_group()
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
                    if forward: exclusive_current_group()
                    result["numerical"]=client.compare(result["reference"],result["instrumented"])
                    result["observer_wall_ratio"]=result["instrumented"]["wall_s"]/result["reference"]["wall_s"]
                    atomic(out/"requests.json",results)
                    if forward:
                        markers=list((directory/'evidence').glob('diagnostic-failure-*.json'))
                        records=attribution_records(directory/'evidence')
                        minimum=16000 if cell['case']=='prefill32k' else 100000
                        invalid_records=any(r.get('attention_share') is None or
                            {v['layer'] for v in r.get('coverage',[])}!={2,3,42} or
                            any(v.get('max_full_sequence_length',0) is None or v.get('max_full_sequence_length',0)<minimum or
                                not v['statistics'].get('complete_prefix') for v in r.get('coverage',[])) for r in records)
                        if not markers and (len(records)!=8 or invalid_records):
                            marker=dict(failure_class='diagnostic_attribution',diagnostic_only=True,unsafe=False,
                                error='Missing complete43-layer/single-stream timing attribution; no zero-cost inference')
                            atomic(directory/'evidence'/'diagnostic-failure-attribution.json',marker)
                            markers=[directory/'evidence'/'diagnostic-failure-attribution.json']
                        result['diagnostic_observation_valid']=not bool(markers)
                        atomic(out/'requests.json',results)
                        if markers: raise DiagnosticFailure('Diagnostic observation rejected; numerical output exact')
                if sum(p.stat().st_size for p in out.rglob("*") if p.is_file())>512*1024**2:
                    raise RuntimeError("Diagnostic evidence budget exceeded")
            except BaseException as exc:
                atomic(directory/"failure.json",dict(error_type=type(exc).__name__,error=repr(exc),utc=time.time()))
                problem=exc
            finally:
                if server is not None:
                    atomic(directory/"process-cleanup.json",stop_cell(server,driver))
                if log_drain is not None:
                    atomic(directory/"log-summary.json",log_drain.close())
            if problem is not None:
                if not forward: raise problem
                classification=classify(problem,directory)
                atomic(directory/'classification.json',classification)
                if not classification['recoverable']: raise problem
                wait_for_correction(classification,cell,directory,out,plan,atomic,deadline)
                d.run(['sha256sum','-c',str(HERE.parents[1].parent/'release/MANIFEST.sha256')])
                for row in json.loads((HERE/'runtime-source-manifest.json').read_text()):
                    if d.sha(row['copy'])!=row['sha256']: raise RuntimeError('Immutable numerical runtime changed during correction')
                importlib.reload(client)
                cell=dict(cell,_retry=cell.get('_retry',0)+1)
                queue.insert(0,cell)
        return results
    finally:
        sampler.stop()
