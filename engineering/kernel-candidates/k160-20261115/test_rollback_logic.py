"""Filesystem sandbox tests of actual rollback functions; no real systemd/network calls."""
import ast
import hashlib
import json
from pathlib import Path
import types

ROOT = Path(__file__).resolve().parent
source = ROOT / "deploy_register_release.py"
tree = ast.parse(source.read_text())
prefix = []
for node in tree.body:
    if isinstance(node,ast.If) and "sys.argv" in ast.unparse(node.test):
        break
    prefix.append(node)
namespace = dict(__file__=str(source),__name__="rollback_sandbox")
exec(compile(ast.Module(body=prefix,type_ignores=[]),str(source),"exec"),namespace)
base = ROOT / "rollback-logic-sandbox-r2"
base.mkdir(exist_ok=False)
results = []
for label,owned,stopped,initial_health,foreign in (
    ("failed-new-instance",True,True,False,False),
    ("preserve-preexisting-stop",False,False,False,False),
    ("reject-foreign-overlay",True,True,False,True),
    ("preserve-running-old-instance",True,False,True,False)):
    case = base / label
    case.mkdir()
    overlay = case / "j36.conf"
    old = case / "original-j16.conf"
    old.write_text("KEEP_OLD")
    content = "owned-overlay"
    if owned:
        overlay.write_text(content)
    state = dict(overlay_owned=owned,stopped_by_this_run=stopped,
        overlay_sha256=hashlib.sha256((content if not foreign else "foreign-mismatch").encode()).hexdigest())
    statepath = case / "state.json"
    statepath.write_text(json.dumps(state))
    calls = []
    status = [initial_health]

    def command(*args,**kwargs):
        calls.append(args)
        if args[:3] == ("systemctl","--user","stop"):
            status[0] = False
        if args[:3] == ("systemctl","--user","start"):
            status[0] = True
        return ""

    namespace.update(STATE=statepath,EVENTS=case/"events.jsonl",OVERLAY=overlay,
        META=dict(launcher="/owned/new-launcher"),command=command,health=lambda:status[0],
        drain=lambda:None,mainpid=lambda:999,
        psutil=types.SimpleNamespace(pid_exists=lambda pid:True,
            Process=lambda pid:types.SimpleNamespace(cmdline=lambda:["/old/launcher"])))
    rejected = False
    try:
        namespace["rollback"]("CPU sandbox test")
    except RuntimeError as exc:
        if not foreign or "Overlay changed" not in str(exc):
            raise
        rejected = True
    assert old.read_text() == "KEEP_OLD"
    if foreign:
        assert rejected and overlay.exists() and not calls
    else:
        assert not overlay.exists()
        starts = [call for call in calls if call[:3] == ("systemctl","--user","start")]
        stops = [call for call in calls if call[:3] == ("systemctl","--user","stop")]
        assert bool(starts) == stopped
        assert bool(stops) == stopped
        assert status[0] == (initial_health or stopped)
    results.append(dict(case=label,passed=True,simulated_commands=calls,foreign_rejected=rejected))
report = dict(all_pass=True,cases=results,real_service_or_network_calls=False,
    controller_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
    scope="Actual rollback function under sandbox paths and mocked service/health operations. "
          "Physical J35 restoration was separately demonstrated after GPU windows; this test does not claim a live J36 rollback occurred.")
with (ROOT / "ROLLBACK-LOGIC-TEST.json").open("x") as stream:
    json.dump(report,stream,indent=2)
print(json.dumps(report),flush=True)
