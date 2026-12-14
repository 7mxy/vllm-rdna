"""CPU tests using the actual canonical installer/StageJ scope functions via AST."""
import ast
import functools
import hashlib
import inspect
import json
import os
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import patch

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(HERE / "runtime-site"))
from j46_diagnostics import observer

CANON=Path("/opt/deepseek-v41/splitk/canonical_moe_reduce.py")
GRAPH=Path("/opt/deepseek-v41/splitk/stagej_graph_install.py")


def function(path,name,namespace):
    node=next(n for n in ast.parse(path.read_text()).body if isinstance(n,ast.FunctionDef) and n.name==name)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[node],type_ignores=[])),str(path),"exec"),namespace)
    return namespace[name]


class Tests(unittest.TestCase):
    def setUp(self):
        self.phase=types.SimpleNamespace(capturing=False,compiling=False)
        self.reducer=types.ModuleType("canonical_cpu_fixture")
        self.reducer.__dict__.update(functools=functools,os=os,enabled=lambda:True,_active=0,_scope=[],
            torch=types.SimpleNamespace(compiler=types.SimpleNamespace(is_compiling=lambda:self.phase.compiling),
                cuda=types.SimpleNamespace(is_current_stream_capturing=lambda:self.phase.capturing)))
        self.install=function(CANON,"install_attention",self.reducer.__dict__)
        self.permit=function(GRAPH,"_permit_scope",dict(functools=functools))
        self.calls=[]
        self.output=object()
        calls,reducer,output=self.calls,self.reducer,self.output
        def projection(instance, hidden:object, bias=None, *, scale:float=1.0, fail:bool=False):
            """The original numerical projection remains the only executed math."""
            calls.append(dict(hidden=hidden,bias=bias,scale=scale,active=reducer._active,scope=list(reducer._scope)))
            if fail: raise ValueError("projection failed")
            return output
        projection.contract="unaltered"
        self.raw=projection
        self.cls=type("Attention",(),dict(_o_proj=projection,prefix="model.layers.2.self_attn"))
        self.module=types.SimpleNamespace(DeepseekV4RDNAAttention=self.cls)
        self.env=patch.dict(os.environ,{"DSV4_CANONICAL_ATTN_TP_REDUCE":"1"})
        self.env.start()
        self.old_obs=getattr(observer.LOCAL,"observer",None)
        self.old_layer=getattr(observer.LOCAL,"layer",None)
        observer.LOCAL.observer=None
        observer.LOCAL.layer=2
    def tearDown(self):
        self.env.stop()
        observer.LOCAL.observer=self.old_obs
        observer.LOCAL.layer=self.old_layer
    def diag(self):
        self.cls._o_proj=observer.method_wrapper(self.cls._o_proj,"_o_proj")
    def graph(self):
        self.permit(self.cls,"_o_proj",self.reducer,("attention",2))
    def invoke(self,**kwargs):
        hidden,bias=object(),object()
        result=self.cls()._o_proj(hidden,bias,scale=2.0,**kwargs)
        self.assertIs(result,self.output)
        self.assertEqual(len(self.calls),1)
        self.assertIs(self.calls[0]["hidden"],hidden)
        self.assertIs(self.calls[0]["bias"],bias)
        self.assertEqual(self.calls[0]["scale"],2.0)
        self.assertEqual(self.calls[0]["active"],1)
        self.assertEqual(self.calls[0]["scope"],[("attention",2)])
        self.assertEqual(self.reducer._active,0)
        self.assertEqual(self.reducer._scope,[])
    def test_metadata_signature_and_original_one_link(self):
        self.install(self.module)
        guarded=self.cls._o_proj
        self.diag()
        wrapped=self.cls._o_proj
        self.assertEqual(inspect.signature(wrapped),inspect.signature(guarded))
        for key in ("__name__","__qualname__","__module__","__doc__","__annotations__"):
            self.assertEqual(getattr(wrapped,key),getattr(guarded,key))
        self.assertEqual(wrapped.contract,"unaltered")
        self.assertIs(wrapped.__wrapped__,guarded.__wrapped__)
        self.assertIs(inspect.unwrap(wrapped),self.raw)
    def test_eager_guarded_execution_once(self):
        self.install(self.module)
        self.diag()
        self.invoke()
    def test_incorrect_direct_capture_still_fails(self):
        self.install(self.module)
        self.diag()
        self.phase.capturing=True
        with self.assertRaisesRegex(RuntimeError,"must execute eagerly"):
            self.cls()._o_proj(object())
        self.assertEqual(self.calls,[])
        self.assertEqual(self.reducer._active,0)
    def test_incorrect_direct_compilation_still_fails(self):
        self.install(self.module)
        self.diag()
        self.phase.compiling=True
        with self.assertRaisesRegex(RuntimeError,"must execute eagerly"):
            self.cls()._o_proj(object())
        self.assertEqual(self.calls,[])
    def test_diagnostic_before_graph_installer_piecewise(self):
        self.install(self.module)
        guarded=self.cls._o_proj
        self.diag()
        self.assertIs(self.cls._o_proj.__wrapped__,self.raw)
        self.graph()
        self.phase.capturing=True
        self.invoke()
        # Existing canonical callable remains guarded; StageJ alone supplies the
        # baseline graph-safe scope. No guard source/flag was changed.
        with self.assertRaisesRegex(RuntimeError,"must execute eagerly"):
            guarded(self.cls(),object())
    def test_graph_installer_before_diagnostic_piecewise(self):
        self.install(self.module)
        self.graph()
        self.diag()
        self.phase.capturing=True
        self.invoke()
    def test_diagnostic_before_canonical_installer(self):
        self.diag()
        self.install(self.module)
        self.graph()
        self.phase.capturing=True
        self.invoke()
    def test_graph_safe_scope_preserves_eager_execution(self):
        self.install(self.module)
        self.diag()
        self.graph()
        self.invoke()
    def test_wraps_alone_reproduces_single_link_failure(self):
        self.install(self.module)
        guarded=self.cls._o_proj
        @functools.wraps(guarded)
        def bad(*args,**kwargs): return guarded(*args,**kwargs)
        self.cls._o_proj=bad
        self.graph()
        self.phase.capturing=True
        with self.assertRaisesRegex(RuntimeError,"must execute eagerly"):
            self.cls()._o_proj(object())
        self.assertEqual(self.calls,[])
    def test_nonprojection_wrapper_keeps_standard_immediate_link(self):
        self.install(self.module)
        guarded=self.cls._o_proj
        other=observer.method_wrapper(guarded,"_forward_prefill")
        self.assertIs(other.__wrapped__,guarded)
    def test_original_exception_and_scope_cleanup_preserved(self):
        self.install(self.module)
        self.diag()
        self.graph()
        self.phase.capturing=True
        with self.assertRaisesRegex(ValueError,"projection failed"):
            self.cls()._o_proj(object(),fail=True)
        self.assertEqual(len(self.calls),1)
        self.assertEqual(self.reducer._active,0)
        self.assertEqual(self.reducer._scope,[])
    def test_admitted_timer_calls_projection_once_without_reordering(self):
        self.install(self.module)
        self.graph()
        self.diag()
        trace=[]
        class Timer:
            control={"layers":[2]}
            def timed(timer,name,fn,args,kwargs):
                trace.append(("before",name))
                result=fn(*args,**kwargs)
                trace.append(("after",name))
                return result
        observer.LOCAL.observer=Timer()
        self.phase.capturing=True
        self.invoke()
        self.assertEqual(trace,[("before","_o_proj"),("after","_o_proj")])
    def test_installer_can_remove_optional_subtimer_without_skipping_math(self):
        self.install(self.module)
        self.diag()
        self.graph()
        class NoTimer:
            control={"layers":[2]}
            def timed(*args): raise AssertionError("StageJ legitimately removed this optional wrapper")
        observer.LOCAL.observer=NoTimer()
        self.phase.capturing=True
        self.invoke()


if __name__=="__main__":
    result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Tests))
    files=[Path(observer.__file__),Path(__file__),CANON,GRAPH]
    (ROOT / "wrapper-validation.json").write_text(json.dumps(dict(passed=result.wasSuccessful(),tests=result.testsRun,
        failures=len(result.failures),errors=len(result.errors),torch_imported="torch" in sys.modules,
        actual_installers_executed_as_cpu_AST=True,source_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}),indent=2))
    raise SystemExit(0 if result.wasSuccessful() else 1)
