"""Verifier recovery tests: sealed identity is location-independent and fail-closed.

The worker's import sequence is reproduced faithfully on CPU: the module-defined
`_hip_sparse_attn_decode` is first replaced by the canonical single-query
partition, then wrapped by the diagnostic physical-KV capture hook, so the
installed attribute is a layered `functools.wraps` chain whose outermost link is
`physical_kv_hook.native`. The recovered verifier must accept that chain while
rejecting an uncorrected or wrong implementation, a wrong flag, a wrong rank
count, a missing mHC module and an unsealed worker dependency.
"""
import functools
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

import canonical_moe_reduce as live_reduce
import canonical_native_attention as live_native
import physical_kv_hook as live_capture
import splitk_worker_attestation as proof

sys.path.insert(0, str(proof.PRIMARY))
import correctness_runtime as contract

HERE = Path(__file__).resolve().parent
OPS_PATH = HERE / 'runtime/vllm/v1/attention/ops/rocm_rdna2_mla_sparse.py'
EXPERT_PATH = HERE / 'runtime/vllm/model_executor/layers/fused_moe/experts/rdna2_mxfp4_moe.py'
MHC_PATH = Path('/opt/deepseek-v41/archive/codex-bench/artifacts/dsv4-perf-20261023/mhc_fixed_partition.py')
MODULE_FILES = {
    contract.ATTENTION: HERE / 'runtime/vllm/models/deepseek_v4/amd/rdna/attention.py',
    contract.MODEL: HERE / 'runtime/vllm/models/deepseek_v4/amd/model.py',
    contract.GROUP: HERE / 'runtime/vllm/distributed/parallel_state.py',
}
ENV = dict(contract.REQUIRED, VLLM_DSV4_MOE_DETERMINISTIC_SPLITK='1')
HOOKS = ['attention_tp', 'kchunk', 'moe_tp', 'rank_order_tp', 'single_query_mla']


def stub_callable(*args, **kwargs):
    return None


def function_at(path):
    def function():
        pass
    function.__code__ = function.__code__.replace(co_filename=str(path))
    return function


def wrapper_chain(function):
    chain, seen = [], set()
    while callable(function) and id(function) not in seen:
        seen.add(id(function))
        chain.append(function)
        function = getattr(function, '__wrapped__', None)
    return chain


def build_modules(canonical=True, capture_layer=True, mutate_attention=None, include_mhc=True):
    owner = SimpleNamespace(forward_mqa=stub_callable, _o_proj=stub_callable)
    attention = SimpleNamespace(__file__=str(MODULE_FILES[contract.ATTENTION]),
                                _hip_sparse_attn_decode=function_at(OPS_PATH),
                                DeepseekV4RDNAAttention=owner)
    if canonical:
        live_native.install(attention)
    if capture_layer:
        live_capture.install(attention)
    live_reduce.install_attention(attention)
    model = SimpleNamespace(__file__=str(MODULE_FILES[contract.MODEL]),
                            DeepseekV4MoE=SimpleNamespace(forward=stub_callable))
    live_reduce.install_model(model)
    group = SimpleNamespace(__file__=str(MODULE_FILES[contract.GROUP]),
                            GroupCoordinator=SimpleNamespace(all_reduce=stub_callable))
    live_reduce.install_group(group)
    experts = SimpleNamespace(__file__=str(EXPERT_PATH),
                              _mxfp4_fp8_gemm_deterministic=function_at(EXPERT_PATH))
    if mutate_attention is not None:
        mutate_attention(attention)
    modules = {contract.ATTENTION: attention, contract.MODEL: model,
               contract.GROUP: group, contract.EXPERTS: experts}
    if include_mhc:
        modules['mhc_fixed_partition'] = SimpleNamespace(__file__=str(MHC_PATH))
    return modules


class Attestation(unittest.TestCase):
    def run_attest(self, modules, extra_env=None, **dist):
        env = dict(ENV, **(extra_env or {}))
        with tempfile.TemporaryDirectory(dir=HERE / 'build', prefix='proof-test-') as directory, \
                patch.dict(os.environ, {**env, 'SPLITK_WORKER_PROOF_DIR': directory}), \
                patch.dict(sys.modules, modules), patch.object(contract, 'verify_kchunk_route'), \
                patch.object(torch.distributed, 'get_rank', return_value=dist.get('rank', 0)), \
                patch.object(torch.distributed, 'get_world_size', return_value=dist.get('world_size', 4)):
            proof.attest()
            return json.loads(Path(directory, 'rank0.json').read_text())

    def test_legitimate_layered_installation_is_accepted(self):
        with patch.dict(os.environ, ENV):
            modules = build_modules()
        live = modules[contract.ATTENTION]._hip_sparse_attn_decode
        sealed = proof.PRIMARY / 'canonical_native_attention.py'
        # The outermost link belongs to the capture hook, not the canonical helper.
        self.assertEqual(Path(live.__code__.co_filename).name, 'physical_kv_hook.py')
        chain = [Path(f.__code__.co_filename).resolve() for f in wrapper_chain(live)]
        self.assertIn((HERE / 'canonical_native_attention.py').resolve(), chain)
        self.assertEqual(hashlib.sha256(chain[1].read_bytes()).hexdigest(),
                         hashlib.sha256(sealed.read_bytes()).hexdigest())
        packet = self.run_attest(modules)
        self.assertEqual(sorted(packet['hooks']), HOOKS)
        self.assertEqual(packet['flags']['VLLM_DSV4_MOE_DETERMINISTIC_SPLITK'], '1')

    def test_missing_canonical_wrapper_is_rejected(self):
        with patch.dict(os.environ, ENV):
            modules = build_modules(canonical=False)
        with self.assertRaisesRegex(RuntimeError, 'sealed implementation'):
            self.run_attest(modules)

    def test_uncorrected_mla_implementation_is_rejected(self):
        with patch.dict(os.environ, ENV):
            modules = build_modules(canonical=False, capture_layer=False)
        with self.assertRaisesRegex(RuntimeError, 'sealed implementation'):
            self.run_attest(modules)

    def test_wrong_mla_implementation_is_rejected(self):
        def mutate(attention):
            attention._hip_sparse_attn_decode = live_native.single_query_call
        with patch.dict(os.environ, ENV):
            modules = build_modules(mutate_attention=mutate)
        with self.assertRaisesRegex(RuntimeError, 'sealed implementation'):
            self.run_attest(modules)

    def test_unexpected_replacement_function_is_rejected(self):
        def mutate(attention):
            attention._hip_sparse_attn_decode = stub_callable
        with patch.dict(os.environ, ENV):
            modules = build_modules(mutate_attention=mutate)
        with self.assertRaisesRegex(RuntimeError, 'sealed implementation'):
            self.run_attest(modules)

    def test_missing_effective_original_flag_is_rejected(self):
        with patch.dict(os.environ, ENV):
            modules = build_modules()
        with self.assertRaisesRegex(RuntimeError, 'Actual worker correction flags missing'):
            self.run_attest(modules, extra_env={'MHC_FIXED': '0'})

    def test_wrong_rank_count_is_rejected(self):
        with patch.dict(os.environ, ENV):
            modules = build_modules()
        with self.assertRaisesRegex(RuntimeError, 'Expected four TP workers'):
            self.run_attest(modules, world_size=2)

    def test_missing_mhc_module_is_rejected(self):
        with patch.dict(os.environ, ENV):
            modules = build_modules(include_mhc=False)
        with self.assertRaisesRegex(RuntimeError, 'Fixed mHC module'):
            self.run_attest(modules)

    def test_request_submission_rendezvous_does_not_modify_inputs_or_results(self):
        with patch.dict(os.environ, ARM_OUT='unused-cpu-test'):
            from splitk_synchronized_reference import SynchronizedPool
        with SynchronizedPool(max_workers=4) as pool:
            result = list(pool.map(lambda item: item * 2, range(4)))
        self.assertEqual(result, [0, 2, 4, 6])
        with SynchronizedPool(max_workers=1) as pool:
            self.assertEqual(list(pool.map(lambda item: item, range(1))), [0])


class WorkerProofs(unittest.TestCase):
    def packet(self, rank, pid, path):
        digest = hashlib.sha256(Path(path).read_bytes()).hexdigest()
        return dict(schema=1, rank=rank, pid=pid, hooks=HOOKS,
                    flags={key: ENV[key] for key in contract.REQUIRED}, files={str(path): digest})

    def write(self, directory, packets):
        for packet in packets:
            (Path(directory) / ('rank%d.json' % packet['rank'])).write_text(json.dumps(packet))

    def test_correct_proofs_are_accepted(self):
        with tempfile.TemporaryDirectory(dir=HERE / 'build', prefix='proofs-') as directory:
            self.write(directory, [self.packet(rank, 100 + rank, __file__) for rank in range(4)])
            files = {str(Path(__file__)): hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
            result = contract.verify_worker_proofs(directory, files, {100, 101, 102, 103})
        self.assertEqual(len(result), 4)

    def test_missing_rank_is_rejected(self):
        with tempfile.TemporaryDirectory(dir=HERE / 'build', prefix='proofs-') as directory:
            self.write(directory, [self.packet(rank, 100 + rank, __file__) for rank in range(3)])
            files = {str(Path(__file__)): hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
            with self.assertRaises(FileNotFoundError):
                contract.verify_worker_proofs(directory, files, {100, 101, 102})

    def test_wrong_dependency_hash_is_rejected(self):
        with tempfile.TemporaryDirectory(dir=HERE / 'build', prefix='proofs-') as directory:
            packets = [self.packet(rank, 100 + rank, __file__) for rank in range(4)]
            packets[2]['files'][str(Path(__file__))] = 'deadbeef'
            self.write(directory, packets)
            files = {str(Path(__file__)): hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
            with self.assertRaisesRegex(RuntimeError, 'Unsealed correction dependency'):
                contract.verify_worker_proofs(directory, files, {100, 101, 102, 103})


if __name__ == '__main__':
    unittest.main()
