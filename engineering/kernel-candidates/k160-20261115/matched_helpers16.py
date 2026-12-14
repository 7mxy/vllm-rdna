"""Import-safe extraction of the pinned benchmark's unchanged request helpers."""
import ast
import hashlib
from pathlib import Path

path=Path(__file__).resolve().parent/"matched_decode.py"
if hashlib.sha256(path.read_bytes()).hexdigest()!="813a5ab9ff0de62ad3b0393d0d25165abc582caf49f78a7b99b3ee6120f481a7":
    raise RuntimeError("Pinned matched benchmark changed")
tree=ast.parse(path.read_text())
names={"metrics","request","acceptance_delta","completed_requests"}
nodes=[]
for node in tree.body:
    if isinstance(node,(ast.Import,ast.ImportFrom)):
        nodes.append(node)
    elif isinstance(node,ast.FunctionDef) and node.name in names:
        nodes.append(node)
    elif isinstance(node,ast.Assign) and any(isinstance(target,ast.Name) and target.id=="PROMPTS" for target in node.targets):
        nodes.append(node)
if {node.name for node in nodes if isinstance(node,ast.FunctionDef)}!=names:
    raise RuntimeError("Benchmark helper definitions missing")
namespace=dict(__name__=__name__,__file__=str(path),BASE=None)
exec(compile(ast.Module(body=nodes,type_ignores=[]),str(path),"exec"),namespace)
PROMPTS=namespace["PROMPTS"]
request=namespace["request"]
metrics=namespace["metrics"]
acceptance_delta=namespace["acceptance_delta"]
completed_requests=namespace["completed_requests"]


def configure(base):
    if not base.startswith("http://127.0.0.1:"):
        raise ValueError("Private loopback diagnostic endpoint required")
    namespace["BASE"]=base
