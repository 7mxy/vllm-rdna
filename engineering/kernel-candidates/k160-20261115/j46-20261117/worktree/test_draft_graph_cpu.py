"""Execute actual DSpark and DFlash graph-mode methods without GPU imports."""
import ast
import enum
import os
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).parent / 'runtime/vllm/v1/worker/gpu/spec_decode'


class Mode(enum.Enum):
    NONE = 0
    PIECEWISE = 1
    FULL_DECODE_ONLY = 2
    FULL = 3

    def decode_mode(self):
        return Mode.FULL if self in (Mode.FULL, Mode.FULL_DECODE_ONLY) else self


def extract(path, classname):
    tree = ast.parse(path.read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == classname)
    method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == 'init_cudagraph_manager')
    return method


class DraftGraphTests(unittest.TestCase):
    def make_runner(self, support=1):
        base = ast.ClassDef(name='Base', bases=[], keywords=[],
                            body=[extract(ROOT / 'dflash/speculator.py', 'DFlashSpeculator')], decorator_list=[])
        derived = ast.ClassDef(name='Derived', bases=[ast.Name(id='Base', ctx=ast.Load())], keywords=[],
                            body=[extract(ROOT / 'dspark/speculator.py', 'DSparkSpeculator')], decorator_list=[])
        module = ast.fix_missing_locations(ast.Module(body=[base, derived], type_ignores=[]))
        namespace = dict(os=os, CUDAGraphMode=Mode,
            AttentionCGSupport=SimpleNamespace(UNIFORM_BATCH=SimpleNamespace(value=1)),
            DFlashCudaGraphManager=lambda config, device, mode, **kw: SimpleNamespace(mode=mode, cudagraph_mode=mode),
            logger=SimpleNamespace(warning=lambda *a: None, info=lambda *a: None))
        exec(compile(module, '<actual graph initialization source>', 'exec'), namespace)
        runner = namespace['Derived']()
        runner.attn_cg_support = SimpleNamespace(min_cg_support=SimpleNamespace(value=support),
                                                min_cg_attn_backend='test')
        runner._speculator_name = 'DSpark'
        runner.vllm_config, runner.device, runner.num_query_per_req = object(), 'cpu', 3
        return runner

    def test_default_preserves_current_eager_draft_with_piecewise_target(self):
        with patch.dict(os.environ, VLLM_DSV4_DSPARK_FULL_DRAFT='0'):
            runner = self.make_runner()
            runner.init_cudagraph_manager(Mode.PIECEWISE)
            self.assertEqual(runner.query_cudagraph_manager.mode, Mode.NONE)

    def test_opt_in_enables_independent_draft_full_graph(self):
        with patch.dict(os.environ, VLLM_DSV4_DSPARK_FULL_DRAFT='1'):
            runner = self.make_runner()
            runner.init_cudagraph_manager(Mode.PIECEWISE)
            self.assertEqual(runner.query_cudagraph_manager.mode, Mode.FULL_DECODE_ONLY)

    def test_enforce_eager_none_is_never_overridden(self):
        with patch.dict(os.environ, VLLM_DSV4_DSPARK_FULL_DRAFT='1'):
            runner = self.make_runner()
            runner.init_cudagraph_manager(Mode.NONE)
            self.assertEqual(runner.query_cudagraph_manager.mode, Mode.NONE)

    def test_unsupported_attention_keeps_existing_fallback(self):
        with patch.dict(os.environ, VLLM_DSV4_DSPARK_FULL_DRAFT='1'):
            runner = self.make_runner(support=0)
            runner.init_cudagraph_manager(Mode.PIECEWISE)
            self.assertEqual(runner.query_cudagraph_manager.mode, Mode.NONE)


if __name__ == '__main__':
    unittest.main()
