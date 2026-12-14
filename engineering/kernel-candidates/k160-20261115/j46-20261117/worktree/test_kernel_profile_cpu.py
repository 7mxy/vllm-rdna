"""CPU mocks verify instrumentation preserves values and bounded lifecycle."""
import ast
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import kernel_profile as profile


class Event:
    def __init__(self, **kwargs):
        pass

    def record(self):
        pass

    def elapsed_time(self, other):
        return 1.25


class ProfileTests(unittest.TestCase):
    def setUp(self):
        profile._cycle, profile._sequence, profile._stage = None, 0, 'target'
        self.torch = SimpleNamespace(
            compiler=SimpleNamespace(is_compiling=lambda: False),
            cuda=SimpleNamespace(Event=Event, is_current_stream_capturing=lambda: False,
                                 synchronize=lambda: None),
            distributed=SimpleNamespace(get_rank=lambda: 0))
        self.modules = patch.dict(sys.modules, torch=self.torch)
        self.modules.start()
        self.addCleanup(self.modules.stop)

    def test_disabled_and_compiling_are_identity(self):
        result = object()
        wrapped = profile.span(lambda value: value, 'test')
        self.assertIs(wrapped(result), result)
        profile._cycle = {'spans': []}
        self.torch.compiler.is_compiling = lambda: True
        self.assertIs(wrapped(result), result)
        self.assertEqual(profile._cycle['spans'], [])

    def test_capture_bypass_and_stage_restore(self):
        profile._cycle = {'spans': []}
        wrapped = profile.span(lambda: 42, 'propose', stage='draft')
        self.torch.cuda.is_current_stream_capturing = lambda: True
        self.assertEqual(wrapped(), 42)
        self.assertEqual(profile._cycle['spans'], [])
        self.torch.cuda.is_current_stream_capturing = lambda: False
        self.assertEqual(wrapped(), 42)
        self.assertEqual(profile._cycle['spans'][0][0], 'draft:propose')
        self.assertEqual(profile._stage, 'target')

    def test_complete_cycle_writes_measured_batch_and_resets(self):
        with tempfile.TemporaryDirectory(dir='/tmp/kilo') as directory:
            root = Path(directory)
            (root / 'enabled').write_text('{}')
            batch = SimpleNamespace(num_tokens=4, num_tokens_after_padding=4,
                num_reqs=1, has_prefill=False, num_draft_tokens=3,
                num_scheduled_tokens=SimpleNamespace(tolist=lambda: [4]))
            runner = SimpleNamespace(execute_model_state=SimpleNamespace(input_batch=batch))
            scheduler = SimpleNamespace(num_scheduled_tokens={'request': 4},
                                        scheduled_spec_decode_tokens={'request': [1, 2, 3]})
            sentinel = object()
            execute = profile.execute_wrapper(lambda *a: None)
            sample = profile.sample_tokens_wrapper(lambda *a: sentinel)
            with patch.dict('os.environ', DSV4_KERNEL_PROFILE_DIR=directory):
                execute(runner, scheduler)
                self.assertIs(sample(runner), sentinel)
                self.assertIsNone(profile._cycle)
                rows = [json.loads(p.read_text()) for p in root.glob('cycles-*')]
                self.assertEqual(rows[0]['query_lengths'], [4])
                self.assertEqual(rows[0]['scheduled_drafts'], {'request': 3})
                self.assertEqual(rows[0]['spans'][0]['event_ms'], 1.25)
                profile._sequence = 96
                self.assertIsNone(profile.trigger())

    def test_named_attention_hooks_exist_in_actual_source(self):
        source = Path(__file__).parent / 'runtime/vllm/models/deepseek_v4/amd/rocm.py'
        tree = ast.parse(source.read_text())
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef)
                   and n.name == 'DeepseekV4ROCMAiterMLAAttention')
        methods = {n.name for n in cls.body if isinstance(n, ast.FunctionDef)}
        self.assertTrue({'forward_mqa', '_forward_decode', '_forward_prefill', '_o_proj'} <= methods)

    def test_rdna_overrides_are_profiled_not_only_base_class(self):
        source = Path(__file__).parent / 'runtime/vllm/models/deepseek_v4/amd/rdna/attention.py'
        tree = ast.parse(source.read_text())
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef)
                   and n.name == 'DeepseekV4RDNAAttention')
        methods = {n.name for n in cls.body if isinstance(n, ast.FunctionDef)}
        self.assertTrue({'forward_mqa', '_forward_decode_rdna', '_forward_prefill', '_o_proj'} <= methods)
        native = lambda *a, **kw: None
        dummy_cls = type('Attention', (), {name: native for name in methods})
        module = SimpleNamespace(__name__='vllm.models.deepseek_v4.amd.rdna.attention',
            DeepseekV4RDNAAttention=dummy_cls, _hip_sparse_attn_decode=native)
        profile.install(module)
        self.assertIsNot(module._hip_sparse_attn_decode, native)
        self.assertIsNot(dummy_cls._forward_decode_rdna, native)


if __name__ == '__main__':
    unittest.main()
