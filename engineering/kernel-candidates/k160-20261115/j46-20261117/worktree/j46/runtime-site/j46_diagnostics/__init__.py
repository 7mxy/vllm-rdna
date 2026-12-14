"""Experimental native general-plugin; fail closed unless explicitly enabled."""
import importlib.abc
import json
import os
from pathlib import Path
import sys
import threading

TARGETS = {"vllm.models.deepseek_v4.amd.rdna.attention": "install_attention",
           "vllm.v1.worker.gpu.model_runner": "install_runner"}
_registered = False


def register():
    global _registered
    if _registered or os.environ.get("J46_DIAGNOSTICS") != "1":
        return
    root = Path(__file__).resolve().parents[3]
    out = Path(os.environ["J46_EVIDENCE_DIR"]).resolve()
    if root not in out.parents or not out.is_dir():
        raise RuntimeError("J46 output must be a pre-created isolated attempt directory")
    from . import observer
    previous = list(sys.meta_path)
    resolving = threading.local()
    installed = []
    class Loader(importlib.abc.Loader):
        def __init__(self, original, name):
            self.original, self.name = original, name
        def create_module(self, spec):
            method = getattr(self.original, "create_module", None)
            return method(spec) if method else None
        def exec_module(self, module):
            self.original.exec_module(module)
            expected = root / "j46/runtime"
            if expected not in Path(module.__file__).resolve().parents:
                raise RuntimeError("Target imported outside isolated numerical runtime")
            getattr(observer, TARGETS[self.name])(module)
    class Finder(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path=None, target=None):
            if fullname not in TARGETS or getattr(resolving,"active",False):
                return None
            resolving.active = True
            try:
                for finder in previous:
                    spec = finder.find_spec(fullname, path, target) if hasattr(finder, "find_spec") else None
                    if spec is not None:
                        spec.loader = Loader(spec.loader, fullname)
                        return spec
                return None
            finally:
                resolving.active = False
    for name, install in TARGETS.items():
        if name in sys.modules:
            if root / "j46/runtime" not in Path(sys.modules[name].__file__).resolve().parents:
                raise RuntimeError("Already-loaded target is not isolated")
            getattr(observer, install)(sys.modules[name])
            installed.append(name)
    sys.meta_path.insert(0, Finder())
    _registered = True
    (out / f"plugin-loaded-{os.getpid()}.json").write_text(json.dumps(dict(pid=os.getpid(),
        targets=TARGETS, already_loaded=installed, source=__file__, semantic_changes=False)))
