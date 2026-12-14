"""CPU-only real allocation/limit inheritance proof, required before J40 stop."""
import ast
import hashlib
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import types

EXPECTED=512*1024**2
SOURCE=Path("/opt/deepseek-v41/kernels/prod-j35/kp_a2a_comm.py")


def required_bytes(command):
    argv=command["argv"]
    world=int(argv[argv.index("--tensor-parallel-size")+1])
    tree=ast.parse(SOURCE.read_text())
    slot_expr=next(n.value for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=="_SLOT" for t in n.targets))
    slot=eval(compile(ast.Expression(slot_expr),str(SOURCE),"eval"),dict(os=types.SimpleNamespace(environ=command["env"])))
    cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=="KpA2A")
    init=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=="__init__")
    size_expr=next(n.value for n in init.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=="size" for t in n.targets))
    size=eval(compile(ast.Expression(size_expr),str(SOURCE),"eval"),dict(self=types.SimpleNamespace(world=world),_SLOT=slot))
    if world!=4 or size<=0: raise ValueError("Unsupported communicator geometry")
    return dict(world=world,slot_bytes=slot,required_bytes=size,source=str(SOURCE),source_sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest())


PROBE=r'''
import json,os,pathlib,resource,shutil,signal,sys,tempfile
signal.signal(signal.SIGXFSZ,signal.SIG_IGN)
size,expected=int(sys.argv[1]),int(sys.argv[2])
directory=pathlib.Path(tempfile.mkdtemp(prefix='j46-resource-',dir='/dev/shm'))
fd=None
result=dict(pid=os.getpid(),uid=os.getuid(),directory=str(directory),group=pathlib.Path('/proc/self/cgroup').read_text().strip(),
            fsize=list(resource.getrlimit(resource.RLIMIT_FSIZE)),memlock=list(resource.getrlimit(resource.RLIMIT_MEMLOCK)),
            nofile=list(resource.getrlimit(resource.RLIMIT_NOFILE)),torch_imported='torch' in sys.modules)
try:
    fd=os.open(directory/'allocation',os.O_RDWR|os.O_CREAT|os.O_EXCL,0o600)
    os.ftruncate(fd,size)
    result['ftruncate_bytes']=os.fstat(fd).st_size
    os.posix_fallocate(fd,0,size)
    result['reserved_bytes']=os.fstat(fd).st_blocks*512
    result['ok']=result['fsize']==[expected,expected] and result['ftruncate_bytes']==size and result['reserved_bytes']>=size
except Exception as exc:
    result.update(ok=False,error_type=type(exc).__name__,error=str(exc),errno=getattr(exc,'errno',None))
finally:
    if fd is not None: os.close(fd)
    shutil.rmtree(directory)
    result['resources_cleaned']=not directory.exists()
print(json.dumps(result))
raise SystemExit(0 if result['ok'] and result['resources_cleaned'] else 2)
'''


def child_probe(command,size,expected=EXPECTED,force_limit=None):
    def limit(): resource.setrlimit(resource.RLIMIT_FSIZE,(force_limit,force_limit))
    result=subprocess.run([command["argv"][0],"-I","-B","-c",PROBE,str(size),str(expected)],
        env=command["env"],capture_output=True,text=True,timeout=90,
        preexec_fn=limit if force_limit is not None else None)
    if not result.stdout.strip(): raise RuntimeError("Resource probe did not return evidence: "+result.stderr)
    record=json.loads(result.stdout)
    record["returncode"]=result.returncode
    return record


def at_least(actual,required):
    return actual==resource.RLIM_INFINITY or (required!=resource.RLIM_INFINITY and actual>=required)


def validate_pair(actual,soft,hard,name):
    parse=lambda value:resource.RLIM_INFINITY if value=="infinity" else int(value)
    if not at_least(actual[0],parse(soft)) or not at_least(actual[1],parse(hard)):
        raise RuntimeError("Diagnostic soft/hard limit below production: "+name)


def preflight(command,d,evidence_dir):
    geometry=required_bytes(command)
    size=geometry["required_bytes"]
    group=Path("/proc/self/cgroup").read_text().strip()
    if not group.endswith("/j46-profile.service"):
        raise RuntimeError("Resource preflight must run inside actual j46-profile.service")
    actual=resource.getrlimit(resource.RLIMIT_FSIZE)
    if actual!=(EXPECTED,EXPECTED) or size>EXPECTED:
        raise RuntimeError(f"Effective file limits{actual} do not match512MiB/required{size}")
    properties=d.run(["systemctl","--user","show","dsv4-c2","-p","LimitFSIZE","-p","LimitFSIZESoft",
        "-p","LimitNOFILE","-p","LimitNOFILESoft","-p","LimitMEMLOCK","-p","LimitMEMLOCKSoft",
        "-p","MemoryMax","-p","TasksMax"]).stdout
    production=dict(line.split("=",1) for line in properties.splitlines() if "=" in line)
    ours=d.run(["systemctl","--user","show","j46-profile","-p","MemoryMax","-p","TasksMax"]).stdout
    own=dict(line.split("=",1) for line in ours.splitlines() if "=" in line)
    if int(production["LimitFSIZE"])!=EXPECTED or int(production["LimitFSIZESoft"])!=EXPECTED:
        raise RuntimeError("Production limit changed; do not guess equivalence")
    for key in ("MemoryMax","TasksMax"):
        if own[key]!=production[key]: raise RuntimeError("Unexpected resource-policy mismatch: "+key)
    for key,kind in (("LimitNOFILE",resource.RLIMIT_NOFILE),("LimitMEMLOCK",resource.RLIMIT_MEMLOCK)):
        validate_pair(resource.getrlimit(kind),production[key+"Soft"],production[key],key)
    available={}
    for path,minimum in ((Path("/dev/shm"),size+64*1024**2),(Path(evidence_dir),2*1024**3)):
        fs=os.statvfs(path)
        available[str(path)]=fs.f_bavail*fs.f_frsize
        if available[str(path)]<minimum: raise RuntimeError("Insufficient filesystem headroom: "+str(path))
    memory=dict(line.split(":",1) for line in Path("/proc/meminfo").read_text().splitlines())
    mem_available=int(memory["MemAvailable"].split()[0])*1024
    if mem_available<2*size: raise RuntimeError("Insufficient CPU memory for bounded allocation preflight")
    child=child_probe(command,size)
    if not child.get("ok") or not child.get("resources_cleaned") or child["returncode"]!=0:
        raise RuntimeError("Actual-service child allocation preflight failed: "+json.dumps(child))
    if child["group"]!=group or child["fsize"]!=list(actual) or child["torch_imported"]:
        raise RuntimeError("Child resource inheritance/context mismatch")
    if child["memlock"]!=list(resource.getrlimit(resource.RLIMIT_MEMLOCK)) or child["nofile"]!=list(resource.getrlimit(resource.RLIMIT_NOFILE)):
        raise RuntimeError("Child memlock/file-descriptor limits changed across exec")
    return dict(passed=True,parent_pid=os.getpid(),actual_service_group=group,parent_fsize=list(actual),
        production=production,diagnostic=own,geometry=geometry,available_filesystem_bytes=available,
        cpu_mem_available_bytes=mem_available,child=child,preflight_resources_cleaned=True)
