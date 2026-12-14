"""Minimal CPU gate for indexing, FP32 order, tails and reversible selection."""
import ast
import copy
import os
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from splitk_cpu_contract import address, chunks, routed_slots, reference, prototype

HERE = Path(__file__).resolve().parent
SOURCE = HERE / 'runtime/csrc/rocm/mxfp4_dot2_moe.cu'
HELPER = 'vllm/model_executor/layers/fused_moe/experts/rdna2_mxfp4_moe.py'
ORIGINAL = Path('/opt/deepseek-v41/historical-projects/dsv4-fast-correct-dspark-20261104/runtime')


def helper(path):
    return next(node for node in ast.parse(path.read_text()).body
                if isinstance(node, ast.FunctionDef) and node.name == '_mxfp4_fp8_gemm_deterministic')


class SplitKContract(unittest.TestCase):
    def test_exact_chunk_boundaries_include_128_tail(self):
        self.assertEqual(chunks(384), [(0, 256), (256, 384)])
        self.assertEqual(chunks(640), [(0, 256), (256, 512), (512, 640)])
        self.assertEqual((len(chunks(4096)) + len(chunks(2048))) * 43, 1032)
        for invalid in (0, 1, 255, 257):
            with self.assertRaises(ValueError):
                chunks(invalid)

    def test_all_workspace_writes_are_disjoint_including_rows_within_block(self):
        for block_m in (1, 2, 4, 8):
            slots, columns, count = block_m * 3, 8, 3
            offsets = {address(z, slot, n, slots, columns) for z in range(count)
                       for slot in range(slots) for n in range(columns)}
            self.assertEqual(offsets, set(range(count * slots * columns)))

    def test_nondivisible_sorted_capacity_has_safe_ignored_tail(self):
        # moe_align's normal max capacity can be M*topk + E*(block_m-1)
        # = 3*2 + 3*(2-1) = 9, while valid padded_count is 6.
        ids = [0, 1, 2, 3, 4, 5, -999, -999, -999]
        self.assertEqual(len(ids) % 2, 1)
        slots = (len(ids) // 2) * 2
        routes = routed_slots(ids, [0, 1, 2, -1], 6, 2, 6)
        values = np.arange(3 * slots * 8, dtype=np.float32).reshape(3, slots, 8)
        self.assertEqual(slots, 8)
        self.assertTrue(np.array_equal(reference(values, routes, 6).view(np.uint32),
                                       prototype(values, routes, 6).view(np.uint32)))

    def test_original_kernel_compute_body_is_byte_unchanged(self):
        def body(path):
            return path.read_text().split('  const int t = threadIdx.x;', 1)[1].split(
                '  // --- Epilogue: apply topk_weight and atomic-add to output ---', 1)[0]
        self.assertEqual(body(SOURCE), body(ORIGINAL / 'csrc/rocm/mxfp4_dot2_moe.cu'))

    def test_ordered_rounding_is_not_replaced_by_tree_or_wide_accumulation(self):
        values = np.array([2**24, 1, -(2**24), 1], dtype=np.float32).reshape(4, 1, 1)
        routes = [(0, 0)]
        ref = reference(values, routes, 1)
        self.assertEqual(ref.item(), 1)
        self.assertEqual(values.astype(np.float64).sum(), 2)
        self.assertEqual(prototype(values, routes, 1).view(np.uint32).item(), ref.view(np.uint32).item())

    def test_routes_missing_ep_and_padded_rows_never_read_unwritten_workspace(self):
        rng = np.random.default_rng(31)
        for block_m in (1, 2, 4, 8):
            rows, capacity = 7, 4 * block_m
            first_count = min(rows - 1, block_m)
            ids = list(range(first_count)) + [rows] * (block_m - first_count)
            ids += [rows] * (capacity - len(ids))
            experts = [0, -1, 1, 0]
            ids[2 * block_m] = rows - 1
            routes = routed_slots(ids, experts, 3 * block_m, block_m, rows)
            values = rng.standard_normal((3, capacity, 8), dtype=np.float32)
            ref = reference(values, routes, rows)
            actual = prototype(values, routes, rows)
            self.assertTrue(np.array_equal(ref.view(np.uint32), actual.view(np.uint32)))
            self.assertFalse(np.isnan(actual).any())

    def test_negative_duplicate_or_out_of_capacity_metadata_is_rejected(self):
        for ids, count in (([0, 0], 2), ([-1, 1], 2), ([0, 1], 4)):
            with self.assertRaises(ValueError):
                routed_slots(ids, [0, 0], count, 1, 2)

    def test_signed_zero_cancellation_and_magnitude_reduction_match(self):
        rng = np.random.default_rng(19)
        for scale in (2.0**-60, 1.0, 2.0**60):
            values = (rng.standard_normal((16, 6, 8)) * scale).astype(np.float32)
            values[1] = -values[0]
            values[2, :, ::2] = np.float32(-0.0)
            routes = [(2, 0), (4, 2), (1, 4)]
            ref = reference(values, routes, 6)
            actual = prototype(values, routes, 6)
            self.assertTrue(np.array_equal(ref.view(np.uint32), actual.view(np.uint32)))

    def test_deterministic_store_branch_has_no_output_atomic(self):
        source = SOURCE.read_text()
        store = source.split('if constexpr (DETERMINISTIC) {', 1)[1].split('} else if constexpr', 1)[0]
        self.assertNotIn('atomicAdd', store)
        self.assertIn('offset_m_base + m', store)
        self.assertIn('__fadd_rn(0.0f, block_c[m][j])', store)
        reduce = source.split('__global__ void moe_splitk_ordered_reduce', 1)[1].split('template <int BLOCK_SIZE_M>', 1)[0]
        self.assertNotIn('atomicAdd', reduce)
        self.assertIn('for (int z = 0; z < chunks; ++z)', reduce)
        self.assertIn('__fadd_rn(value, partials[', reduce)
        self.assertIn('output[(int64_t)route * columns + n]', reduce)

    def test_original_helper_fallback_ast_is_unchanged(self):
        old = helper(ORIGINAL / HELPER)
        new = copy.deepcopy(helper(HERE / 'runtime' / HELPER))
        selected = [node for node in new.body if isinstance(node, ast.If)
                    and 'VLLM_DSV4_MOE_DETERMINISTIC_SPLITK' in ast.unparse(node.test)]
        self.assertEqual(len(selected), 1)
        new.body.remove(selected[0])
        self.assertEqual(ast.dump(old), ast.dump(new))

    def test_reference_stays_selected_for_single_chunk_and_requires_correction_flag(self):
        function = helper(HERE / 'runtime' / HELPER)
        ns = dict(os=os, BLOCK_KN_SIZE=256,
                  torch=SimpleNamespace(Tensor=object, device=object, empty=lambda *a, **k: None))
        exec(compile(ast.Module(body=[function], type_ignores=[]), '<isolated-helper>', 'exec'), ns)
        calls = []
        arguments = [lambda *args: calls.append(args), SimpleNamespace(shape=(1, 128)),
                     None, None, None, None, None, None, None, 1, 1, 'cpu']
        with patch.dict(os.environ, VLLM_DSV4_MOE_DETERMINISTIC_SPLITK='1',
                        VLLM_DSV4_MOE_DETERMINISTIC_KCHUNK='1'):
            ns[function.name](*arguments)
        self.assertEqual(len(calls), 1)
        with patch.dict(os.environ, VLLM_DSV4_MOE_DETERMINISTIC_SPLITK='1',
                        VLLM_DSV4_MOE_DETERMINISTIC_KCHUNK='0'):
            with self.assertRaises(RuntimeError):
                ns[function.name](*arguments)

    def test_declared_gpu_matrix_stays_inside_supported_abi_and_covers_projections(self):
        import splitk_kernel_matrix
        cases = splitk_kernel_matrix.CASES
        self.assertTrue({'gate-up-c1', 'gate-up-c4', 'down-c1', 'down-c4',
                         'all-remote-zero', 'cancellation-order', 'prefill512'} <=
                        {case['name'] for case in cases})
        for case in cases:
            self.assertEqual(case['k'] % 128, 0)
            self.assertGreater(case['k'], 256)
            self.assertEqual(case['n'] % 8, 0)
            self.assertIn(case['block'], (1, 2, 4, 8))


if __name__ == '__main__':
    unittest.main()
