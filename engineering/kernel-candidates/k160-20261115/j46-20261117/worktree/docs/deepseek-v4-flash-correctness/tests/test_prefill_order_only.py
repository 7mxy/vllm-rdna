"""Execute the actual staged ordering helper on CPU, without importing vLLM."""
import ast
from collections import Counter
import json
from pathlib import Path
import unittest

import torch

HERE = Path(__file__).resolve().parent
SOURCE = Path('<DATA>/dsv4-r20cand-20261103/vllm/models/deepseek_v4/amd/rdna/attention.py')
module = ast.parse(SOURCE.read_text())
helper = next(node for node in module.body if isinstance(node, ast.FunctionDef)
              and node.name == '_canonicalize_sparse_indices')
namespace = {'torch': torch}
exec(compile(ast.Module(body=[helper], type_ignores=[]), str(SOURCE), 'exec'), namespace)
canonicalize = namespace['_canonicalize_sparse_indices']


class OrderOnlyTest(unittest.TestCase):
    def tearDown(self):
        self.assertFalse(torch.cuda.is_initialized(), 'CPU test must not initialize GPUs')

    def test_permutations_have_identical_traversal_without_changing_input(self):
        a = torch.tensor([[7, 1, 4, 2]], dtype=torch.int32, device='cpu')
        z = torch.tensor([[2, 4, 7, 1]], dtype=torch.int32, device='cpu')
        original = a.clone()
        lengths = torch.tensor([4], dtype=torch.int32)
        x, y = canonicalize(a, lengths, 10), canonicalize(z, lengths, 10)
        self.assertTrue(torch.equal(x, y))
        self.assertTrue(torch.equal(a, original))
        self.assertEqual(Counter(x[0].tolist()), Counter(a[0].tolist()))
        self.assertEqual(x.dtype, a.dtype)

    def test_padding_is_not_promoted_and_duplicate_membership_is_preserved(self):
        a = torch.tensor([[8, 3, 3, 99, -1], [4, 2, 8, 99, 99]], dtype=torch.int32)
        lengths = torch.tensor([3, 2], dtype=torch.int32)
        actual = canonicalize(a, lengths, 10)
        self.assertEqual(actual.tolist(), [[3, 3, 8, -1, -1], [2, 4, -1, -1, -1]])

    def test_isolated_configuration_does_not_bundle_tie_or_math_changes(self):
        cfg = json.loads((HERE / 'FIRST-DIVERGENCE-ORDER-CORRECTION.json').read_text())
        env = cfg['env_overrides']
        self.assertEqual(env['VLLM_DSV4_CANONICAL_PREFILL_INDICES'], '1')
        for key in ('VLLM_DSV4_INDEXER_PREFILL_STABLE_TOPK', 'VLLM_DSV4_CANONICAL_DECODE_INDICES',
                    'VLLM_DSV4_DETERMINISTIC_TOPK', 'VLLM_DSV4_MOE_FP32_REDUCE'):
            self.assertEqual(env[key], '0')
        self.assertFalse(cfg['gpu_validated'])
        self.assertFalse(cfg['automatic_launch_allowed'])


if __name__ == '__main__':
    assert not torch.cuda.is_initialized()
    unittest.main()
