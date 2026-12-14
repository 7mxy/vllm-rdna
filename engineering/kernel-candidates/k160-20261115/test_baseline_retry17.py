"""CPU AST regression: keep original guard and exact benchmark subprocesses."""
import ast
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parent
old_path=ROOT/"register-a36-controller.py"
new_path=ROOT/"A36-RETRY-CPU-RENDER-20261117.py"
trees=[ast.parse(path.read_text()) for path in (old_path,new_path)]
message="Current-production bare J36 baseline worker flags not matched"


def guards(tree):
    return [node.test for node in ast.walk(tree) if isinstance(node,ast.If) and any(
        isinstance(item,ast.Raise) and isinstance(item.exc,ast.Call) and item.exc.args and
        isinstance(item.exc.args[0],ast.Constant) and item.exc.args[0].value==message for item in node.body)]


before,after=map(guards,trees)
assert len(before)==len(after)==1
assert ast.dump(before[0],include_attributes=False)==ast.dump(after[0],include_attributes=False)


def commands(tree):
    return [ast.dump(node,include_attributes=False) for node in ast.walk(tree) if isinstance(node,ast.Call) and
        isinstance(node.func,ast.Attribute) and isinstance(node.func.value,ast.Name) and node.func.value.id=="subprocess" and node.func.attr=="run"]


assert commands(trees[0])==commands(trees[1])
rendered=new_path.read_text()
assert rendered.index('(OUT/"bare-production-worker-proof.json").write_text')<rendered.index('raise RuntimeError("Worker flag visibility unavailable')
assert 'missing_flags' in rendered and 'spt_noenv' in rendered
assert 'observed_environment.get(key)' in rendered
report=dict(passed=True,original_assertion_ast_unchanged=True,benchmark_commands_ast_unchanged=True,
    proof_saved_before_validation=True,missing_flags_not_defaulted_to_zero=True,
    old_controller_sha256=hashlib.sha256(old_path.read_bytes()).hexdigest(),
    retry_controller_sha256=hashlib.sha256(new_path.read_bytes()).hexdigest(),gpu_context_created=False)
with (ROOT/"A36-RETRY-HARNESS-CPU-REGRESSION-20261117.json").open("x") as stream:
    json.dump(report,stream,indent=2)
print(json.dumps(report))
