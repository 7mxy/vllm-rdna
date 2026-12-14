"""Startup-only IPC byte-budget/ownership checks; no vLLM or GPU imports."""
import ast
import hashlib
import json
import os
from pathlib import Path
import shutil
import stat
import subprocess
import tempfile
import types
from uuid import uuid4

HERE = Path(__file__).resolve().parent
LIMIT = 107
PYTHON = "/opt/deepseek-v41/venv/bin/python"


def byte_check(path, limit=LIMIT):
    value = os.fsencode(path)
    if b"\0" in value or len(value) > limit:
        raise ValueError(f"IPC path has{len(value)} bytes; limit{limit}: {path}")
    return len(value)


def generated_paths(base):
    source = HERE / "runtime/vllm/utils/network_utils.py"
    tree = ast.parse(source.read_text())
    function = next(node for node in tree.body if isinstance(node,ast.FunctionDef) and node.name == "get_open_zmq_ipc_path")
    namespace = dict(envs=types.SimpleNamespace(VLLM_RPC_BASE_PATH=str(base)),uuid4=uuid4)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[function],type_ignores=[])),str(source),"exec"),namespace)
    roles = ["engine_input","engine_output","frontend_client","engine_handshake","ple_if_enabled"]
    roles += [f"tp{rank}_{kind}" for rank in range(4) for kind in ("subscribe","notify")]
    paths = {role:namespace[function.name]().removeprefix("ipc://") for role in roles}
    return paths, hashlib.sha256(source.read_bytes()).hexdigest()


def create_private():
    path = Path(tempfile.mkdtemp(prefix="j46r-",dir="/tmp"))
    nonce = uuid4().hex
    owner = dict(uid=os.getuid(),nonce=nonce,attempt="J46-authorised-retry-02")
    fd = os.open(path / ".j46-owner.json",os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
    with os.fdopen(fd,"w") as stream:
        json.dump(owner,stream)
        stream.flush()
        os.fsync(stream.fileno())
    return path, nonce


def ownership(env):
    path = Path(env["TMPDIR"])
    if path.parent != Path("/tmp") or not path.name.startswith("j46r-") or path.is_symlink():
        raise ValueError("Not a private attempt-owned IPC root")
    meta = path.stat()
    if not stat.S_ISDIR(meta.st_mode) or meta.st_uid != os.getuid() or stat.S_IMODE(meta.st_mode) != 0o700:
        raise ValueError("Unsafe IPC owner/permissions")
    marker = path / ".j46-owner.json"
    if marker.is_symlink() or marker.stat().st_uid != os.getuid():
        raise ValueError("Unsafe ownership marker")
    owner = json.loads(marker.read_text())
    if owner["uid"] != os.getuid() or owner["nonce"] != env["J46_IPC_NONCE"]:
        raise ValueError("Attempt ownership mismatch")
    if any(env.get(key) != str(path) for key in ("TMPDIR","TMP","TEMP","VLLM_RPC_BASE_PATH")):
        raise ValueError("Child IPC environment is not consistently propagated")
    return path, owner


PROBE = r'''
import json,os,sys,socket,tempfile,multiprocessing.connection
import zmq
paths=json.loads(sys.argv[1])
assert 'torch' not in sys.modules
assert tempfile.gettempdir()==os.environ['TMPDIR']==os.environ['VLLM_RPC_BASE_PATH']
context=zmq.Context()
for path in paths.values():
    assert len(os.fsencode(path))<=zmq.IPC_PATH_MAX_LEN
    sock=context.socket(zmq.PAIR)
    sock.setsockopt(zmq.LINGER,0)
    try: sock.bind('ipc://'+path)
    finally: sock.close()
    if os.path.exists(path): os.unlink(path)
context.term()
mp=multiprocessing.connection.arbitrary_address('AF_UNIX')
assert len(os.fsencode(mp))<=zmq.IPC_PATH_MAX_LEN
sock=socket.socket(socket.AF_UNIX)
try: sock.bind(mp)
finally: sock.close()
if os.path.exists(mp): os.unlink(mp)
print(json.dumps(dict(rank=os.environ['J46_PROBE_RANK'],tmpdir=tempfile.gettempdir(),rpc=os.environ['VLLM_RPC_BASE_PATH'],
    limit=zmq.IPC_PATH_MAX_LEN,zmq_binds=len(paths),multiprocessing_path=mp,multiprocessing_path_bytes=len(os.fsencode(mp)),torch_imported=False)))
'''


def preflight(command):
    env = command["env"]
    path, owner = ownership(env)
    forbidden = ("--kv-transfer-config","--model-loader-extra-config","--load-format")
    if any(key in command["argv"] for key in forbidden):
        raise ValueError("Additional connector/weight-cache IPC constructors need explicit coverage")
    paths, digest = generated_paths(path)
    lengths = {role:byte_check(value) for role,value in paths.items()}
    if len(set(paths.values())) != len(paths):
        raise ValueError("IPC UUID collision")
    # Conservative rank-suffix reserve, in addition to actual UUID-only callers.
    reserve = str(path / ("worker-tp3-notify-"+str(uuid4())))
    byte_check(reserve)
    probes = []
    for rank in range(4):
        child_env = {key:env[key] for key in ("PATH","HOME","LANG","TMPDIR","TMP","TEMP","VLLM_RPC_BASE_PATH")}
        child_env["J46_PROBE_RANK"] = str(rank)
        result = subprocess.run([PYTHON,"-I","-B","-c",PROBE,json.dumps(paths)],env=child_env,
                                check=True,capture_output=True,text=True,timeout=30)
        row = json.loads(result.stdout)
        if row["limit"] != LIMIT or row["tmpdir"] != str(path) or row["rpc"] != str(path) or row["torch_imported"]:
            raise ValueError("Actual runtime IPC limit/environment probe failed")
        probes.append(row)
    return dict(passed=True,private_directory=str(path),owner_uid=owner["uid"],mode="0700",
        actual_constructor_source_sha256=digest,actual_generated_paths=paths,path_bytes=lengths,
        max_actual_path_bytes=max(lengths.values()),platform_limit_bytes=LIMIT,
        conservative_worker_suffix_bytes=len(os.fsencode(reserve)),child_process_probes=probes,
        inactive_constructors="Moocake/KV connector and weight-cache daemon not selected by unchanged CLI; fail closed if enabling flags appear",
        rendezvous_file_note="file://vllm_dist_<uuidhex> is not AF_UNIX; it also uses the short TMPDIR",
        numerical_runtime_or_attention_changed=False)


def cleanup(env):
    path = Path(env["TMPDIR"])
    if not path.exists():
        return dict(already_absent=True,path=str(path))
    ownership(env)
    if not shutil.rmtree.avoids_symlink_attacks:
        raise RuntimeError("Refusing cleanup without fd-safe rmtree")
    shutil.rmtree(path)
    return dict(removed_attempt_owned_directory=True,path=str(path))


def inspect_live(env):
    path,_ = ownership(env)
    sockets = []
    for parent,dirs,names in os.walk(path,followlinks=False):
        for name in names:
            item = Path(parent)/name
            info = item.lstat()
            if stat.S_ISSOCK(info.st_mode):
                sockets.append(dict(path=str(item),bytes=byte_check(item),uid=info.st_uid))
    return dict(directory=str(path),sockets=sockets,all_observed_paths_fit=True)
