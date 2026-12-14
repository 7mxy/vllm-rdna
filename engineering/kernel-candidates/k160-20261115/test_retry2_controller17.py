"""CPU AST regression for real env-i retry; no removed guards or benchmark edits."""
import ast
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parent
paths=[ROOT/"register-a36-controller.py",ROOT/"A36-RETRY2-CPU-RENDER-20261117.py"]
trees=[ast.parse(path.read_text()) for path in paths]
message="Current-production bare J36 baseline worker flags not matched"
guards=[]
commands=[]
for tree in trees:
    guards.append([ast.dump(node.test,include_attributes=False) for node in ast.walk(tree) if isinstance(node,ast.If) and
        any(isinstance(item,ast.Raise) and isinstance(item.exc,ast.Call) and item.exc.args and
        isinstance(item.exc.args[0],ast.Constant) and item.exc.args[0].value==message for item in node.body)])
    commands.append([ast.dump(node,include_attributes=False) for node in ast.walk(tree) if isinstance(node,ast.Call) and
        isinstance(node.func,ast.Attribute) and isinstance(node.func.value,ast.Name) and
        node.func.value.id=="subprocess" and node.func.attr=="run"])
assert guards[0]==guards[1] and len(guards[0])==1
assert commands[0]==commands[1]
text=paths[1].read_text()
assert text.index("prepare_launcher_environment(source)")<text.index('(OUT / "candidate-launcher.sh").write_text(source)')
assert text.index('(OUT/"bare-production-worker-proof.json").write_text')<text.index('raise RuntimeError("Worker flag visibility unavailable')
with (ROOT/"A36-RETRY2-CONTROLLER-CPU-REGRESSION-20261117.json").open("x") as stream:
    json.dump(dict(passed=True,original_guard_unchanged=True,benchmark_commands_unchanged=True,exec_whitelist_repaired_before_launch=True,
        proof_saved_before_guard=True,generated_sha256=hashlib.sha256(paths[1].read_bytes()).hexdigest(),gpu_context_created=False),stream,indent=2)
print("A36_RETRY2_CONTROLLER_CPU passed; original guard and benchmark commands unchanged")
