"""CPU tests of diagnostic isolation, including aliased input/output and graph skip."""
import os
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch
import torch

sys.path.insert(0, '/opt/deepseek-v41/kernels/kp_v41')
import kp_v41_iq as iq


class CompareTest(unittest.TestCase):
    def execute(self, *, different=False, capturing=False, enabled=True):
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent) as tmp:
            marker = Path(tmp) / 'enabled'
            if enabled:
                marker.touch()
            graph = types.ModuleType('vllm.compilation.breakable_cudagraph')
            graph.BreakableCUDAGraphCapture = types.SimpleNamespace(current=lambda: object() if capturing else None)
            forward = types.ModuleType('vllm.forward_context')
            forward.is_forward_context_available = lambda: True
            forward.get_forward_context = lambda: types.SimpleNamespace(attn_metadata={}, is_padding=torch.zeros(2, dtype=torch.bool))
            modules = {'vllm': types.ModuleType('vllm'), 'vllm.compilation': types.ModuleType('vllm.compilation'),
                       'vllm.compilation.breakable_cudagraph': graph, 'vllm.forward_context': forward}
            calls = []
            def fake(self_, output, hidden, *args, route_override=None, **kwargs):
                calls.append(route_override)
                output.copy_(hidden * 2 + (1 if different and route_override else 0))
            x = torch.tensor([[1., 2.], [3., 4.]])
            logs = []
            with patch.dict(sys.modules, modules), patch.dict(os.environ, {'DSV4_KP_IQ_COMPARE_MARKER': str(marker)}), \
                    patch.object(iq, '_S', {}), patch.object(iq, '_iq_forward', fake), \
                    patch.object(iq, '_rank', lambda: 0), patch.object(iq, '_log', logs.append):
                if different:
                    with self.assertRaisesRegex(RuntimeError, 'local bitwise mismatch'):
                        iq._compare_iq_paths(None, x, x, {'layer': 0}, torch.ones(2), torch.zeros(2, dtype=torch.int64), None)
                    self.assertTrue(list(Path(tmp).glob('iq-mismatch-*.pt')))
                    return
                result = iq._compare_iq_paths(None, x, x, {'layer': 0}, torch.ones(2), torch.zeros(2, dtype=torch.int64), None)
            return result, x, calls

    def test_matching_paths_preserve_old_result_even_when_output_aliases_input(self):
        result, out, calls = self.execute()
        self.assertTrue(result)
        self.assertTrue(torch.equal(out, torch.tensor([[2., 4.], [6., 8.]])))
        self.assertEqual(calls, [False, False, True])

    def test_difference_saves_evidence_and_fails(self):
        self.execute(different=True)

    def test_graph_capture_never_executes_comparison_kernels(self):
        result, out, calls = self.execute(capturing=True)
        self.assertFalse(result)
        self.assertEqual(calls, [])

    def test_marker_disabled_keeps_uninstrumented_baseline(self):
        result, out, calls = self.execute(enabled=False)
        self.assertFalse(result)
        self.assertEqual(calls, [])


if __name__ == '__main__':
    unittest.main()
