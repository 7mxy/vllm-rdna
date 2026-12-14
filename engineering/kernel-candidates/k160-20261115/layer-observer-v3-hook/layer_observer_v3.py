"""Clear selected target-row state before a DSpark draft reuses decoder classes."""
import functools
import hashlib
import json
import os
from pathlib import Path
import importlib.util

ROOT=Path(__file__).resolve().parents[1]
path=ROOT/"layer-observer-v2-hook/layer_observer_v2.py"
if hashlib.sha256(path.read_bytes()).hexdigest()!="0142f99c438e76ce0c766561d636b739a611560f23cb0122efee79e58c1b89e2":
    raise RuntimeError("Layer trace reference changed")
spec=importlib.util.spec_from_file_location("_scoped_layer_observer_impl",path)
impl=importlib.util.module_from_spec(spec)
spec.loader.exec_module(impl)
original_patch=impl.patch


def patch(module):
    original_patch(module)
    cls=module.DeepseekV4Model
    original=cls.forward
    if getattr(original,"_layer_observer_model_boundary",False):
        return
    out=Path(os.environ["ARM_OUT"])
    (out/("layer-model-boundary-install-"+str(os.getpid())+".json")).write_text(json.dumps(dict(
        installed=True,original_model_forward_preserved=True,clears_before_draft=True,
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())))

    @functools.wraps(original)
    def forward(self,*args,**kwargs):
        try:
            return original(self,*args,**kwargs)
        finally:
            if impl._state["active"]:
                record=dict(label=impl._state["label"],position=impl._state["position"],row=impl._state["row"],
                            target_scope_closed=True,records=impl._state["records"])
                with (out/("layer-model-return-"+str(os.getpid())+".jsonl")).open("a") as stream:
                    stream.write(json.dumps(record)+"\n")
            impl._state.update(active=False,label=None,row=None,position=None)
    forward._layer_observer_model_boundary=True
    cls.forward=forward


impl.patch=patch
install=impl.install
# Expose state/helpers for CPU-only regression tests; all values are metadata.
_state=impl._state
_completed=impl._completed
find_row=impl.find_row
