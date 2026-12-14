"""Execute serving-source bookkeeping kernels on CPU, not a GPU qualification.

The tiny TL shim supplies scalar/pointer operations; the tested control flow is
AST-extracted verbatim from the runtime. No vLLM import or GPU initialization.
"""
import ast
import inspect
import json
import os
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parent
RUNTIME = ROOT / 'runtime'


class Ptr:
    def __init__(self, tensor, offset=0):
        self.data = tensor.reshape(-1)
        self.offset = offset

    def __add__(self, offset):
        return Ptr(self.data, self.offset + offset)

    def __sub__(self, offset):
        return Ptr(self.data, self.offset - offset)


class TL:
    int64 = torch.int64
    int32 = torch.int32
    float32 = torch.float32
    constexpr = object
    request = 0

    def program_id(self, axis):
        return torch.tensor(self.request if axis == 0 else 0)

    def num_programs(self, axis):
        return 4

    def load(self, ptr, mask=True, other=0):
        offset = torch.as_tensor(ptr.offset).long()
        mask = torch.as_tensor(mask).bool().expand_as(offset)
        safe = torch.where(mask, offset, 0)
        return torch.where(mask, ptr.data[safe], other).clone()

    def store(self, ptr, value, mask=True):
        offset = torch.as_tensor(ptr.offset).long()
        mask = torch.as_tensor(mask).bool().expand_as(offset)
        values = torch.as_tensor(value).to(ptr.data.dtype).expand_as(offset)
        ptr.data[offset[mask]] = values[mask]

    def zeros(self, shape, dtype):
        return torch.zeros(shape, dtype=dtype)

    def maximum(self, a, b):
        return torch.maximum(torch.as_tensor(a), torch.as_tensor(b))

    def minimum(self, a, b):
        return torch.minimum(torch.as_tensor(a), torch.as_tensor(b))

    def where(self, condition, a, b):
        return torch.where(torch.as_tensor(condition), torch.as_tensor(a), torch.as_tensor(b))

    def arange(self, a, b):
        return torch.arange(a, b)

    def argmax(self, value, axis=0):
        return torch.argmax(value, dim=axis)


tl = TL()


def extract(relative, names, namespace=None):
    tree = ast.parse((RUNTIME / relative).read_text())
    nodes = []
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name in names:
            node.decorator_list = []
            nodes.append(node)
    assert {n.name for n in nodes} == set(names)
    module = ast.Module(body=[ast.ImportFrom(module='__future__',
        names=[ast.alias(name='annotations')], level=0), *nodes], type_ignores=[])
    ns = dict(tl=tl, torch=torch, os=os, tl_rand32=lambda *a, **kw: 0.5)
    ns.update(namespace or {})
    exec(compile(ast.fix_missing_locations(module), relative, 'exec'), ns)
    return ns


def check_acceptance_and_state():
    sample_path = 'vllm/v1/worker/gpu/spec_decode/rejection_sampler_utils.py'
    ns = extract(sample_path, ['_compute_global_target_argmax',
                              '_rejection_kernel', '_insert_resampled_kernel'])
    state = extract('vllm/v1/worker/gpu/input_batch.py',
                    ['_get_num_sampled_and_rejected_kernel', '_post_update_kernel'])
    cases = 0
    # Includes zero drafts, every rejection point, full acceptance and placeholders.
    for width in (0, 1, 3, 5):
        for accepted in range(width + 1):
            for placeholder in (False, True):
                if placeholder and accepted == width:
                    continue
                drafts = list(range(10, 10 + width))
                if placeholder:
                    drafts[accepted] = -1
                argmax = list(range(10, 10 + width)) + [42]
                if accepted < width:
                    argmax[accepted] = 71
                sampled = torch.full((4, width + 1), -1, dtype=torch.int64)
                # Deliberately permute live state indices; no cross-request state.
                mapping = torch.tensor([3, 0, 2, 1])
                cu = torch.arange(5) * (width + 1)
                draft_rows = torch.tensor([[99, *drafts]] * 4)
                max_ids = torch.tensor([argmax] * 4)
                counts = torch.zeros(4, dtype=torch.int64)
                zero = torch.zeros(4)
                pos = torch.arange(4 * (width + 1)) + 58996
                pointer_args = dict(
                    sampled_ptr=Ptr(sampled), sampled_stride=width + 1,
                    rejected_steps_ptr=Ptr(counts),
                    target_rejected_logsumexp_ptr=Ptr(zero.clone()),
                    draft_rejected_logsumexp_ptr=Ptr(zero.clone()),
                    target_local_argmax_ptr=Ptr(max_ids), target_local_argmax_stride=1,
                    target_local_max_ptr=Ptr(torch.ones_like(max_ids).float()),
                    target_local_max_stride=1,
                    draft_sampled_ptr=Ptr(draft_rows), cu_num_logits_ptr=Ptr(cu),
                    idx_mapping_ptr=Ptr(mapping), temp_ptr=Ptr(zero), seed_ptr=Ptr(zero),
                    pos_ptr=Ptr(pos), vocab_num_blocks=1,
                    PADDED_VOCAB_NUM_BLOCKS=1, HAS_DRAFT_LOGITS=False,
                    SYNTHETIC_MODE=False, USE_BLOCK_VERIFICATION=False)
                fn = ns['_rejection_kernel']
                args = {name: pointer_args.get(name, 0) for name in inspect.signature(fn).parameters}
                for req in range(4):
                    tl.request = req
                    fn(**args)
                    assert counts[req] == accepted
                    ns['_insert_resampled_kernel'](
                        Ptr(sampled), width + 1, Ptr(counts),
                        Ptr(torch.tensor([42] * 4)), 1, Ptr(torch.ones(4)), 1, 1,
                        Ptr(cu), Ptr(mapping.repeat_interleave(width + 1)),
                        Ptr(zero), 1)
                expected = list(range(10, 10 + accepted)) + [42 if accepted == width else 71]
                assert sampled[:, :accepted + 1].tolist() == [expected] * 4
                assert (sampled[:, accepted + 1:] == -1).all()
                computed = torch.tensor([58996, 100, 200, 300])
                before = computed.clone()
                total = computed.clone()
                token_store = torch.full((4, 60010), -1, dtype=torch.int64)
                rejected = torch.empty(4, dtype=torch.int64)
                for req in range(4):
                    tl.request = req
                    state['_get_num_sampled_and_rejected_kernel'](
                        Ptr(counts), Ptr(rejected), Ptr(torch.full((4,), 60000)),
                        Ptr(cu), Ptr(mapping), Ptr(torch.zeros(4)))
                    state['_post_update_kernel'](
                        Ptr(mapping), Ptr(computed), Ptr(torch.zeros(4).long()),
                        None, 0, Ptr(sampled), width + 1, Ptr(counts), Ptr(rejected),
                        Ptr(cu), Ptr(token_store), 60010, Ptr(total))
                assert torch.equal(computed, before + accepted + 1)
                assert torch.equal(total, before + accepted + 1)
                for slot in range(4):
                    assert token_store[slot, before[slot]:total[slot]].tolist() == expected
                    assert (token_store[slot, total[slot]:] == -1).all()
                # These CPU kernels establish logical cache commit, not physical KV bytes.
                cases += 1
    return dict(cases=cases, actual_source_greedy_acceptance=True,
                zero_partial_full_and_placeholder=True, logical_commit_rollback=True,
                permuted_request_isolation=True, physical_kv_bytes='GPU gate required',
                eos_and_output_budget='engine GPU gate required')


def check_decode_mapping():
    seen = {}
    def mapping(ids, request, table, block_size, valid):
        seen['ids'] = ids.clone()
        lens = (ids >= 0).sum(-1) * valid
        rows = []
        for i, n in enumerate(lens.tolist()):
            row = ids[i, :n].long()
            assert (row >= 0).all()
            rows.append(table[request[i], row // block_size] * block_size + row % block_size)
        return torch.cat(rows), torch.cat([torch.tensor([0]), lens.cumsum(0)]), lens
    ns = extract('vllm/models/deepseek_v4/amd/rdna/attention.py', ['_forward_decode_rdna'], {
        'compute_global_topk_ragged_indices_and_indptr': mapping,
        '_hip_sparse_attn_decode': lambda **kw: seen.update(native=kw)})
    rows = torch.tensor([[7, 1, 5, 0, -1, -1], [9, 2, 8, 1, 0, -1],
                         [-1, -1, -1, -1, -1, -1], [4, 3, 2, 1, 0, -1]], dtype=torch.int32)
    table = torch.tensor([[4, 1, 3], [0, 2, 4]], dtype=torch.int32)
    metadata = NS(num_decode_tokens=4, num_decodes=2,
        token_to_req_indices=torch.tensor([0, 1, 0, 1]),
        is_valid_token=torch.tensor([True, True, True, False]),
        decode_swa_ragged_indices=torch.empty(0), decode_swa_ragged_indptr=torch.zeros(5))
    obj = NS(compress_ratio=4, topk_indices_buffer=rows.clone(),
             swa_cache_layer=NS(kv_cache=None), attn_sink=None, scale=.5)
    attn = NS(block_table=table, block_size=16)
    for flag in ('0', '1'):
        with patch.dict(os.environ, {'VLLM_DSV4_CANONICAL_DECODE_INDICES': flag}):
            ns['_forward_decode_rdna'](obj, torch.zeros(4, 16, 512), None,
                                      metadata, attn, False, None)
        assert torch.equal(obj.topk_indices_buffer, rows)
        assert torch.equal(seen['ids'].sort().values, rows.sort().values)
        if flag == '0':
            assert torch.equal(seen['ids'], rows)
        else:
            assert seen['ids'][0].tolist() == [0, 1, 5, 7, -1, -1]
        indptr = seen['native']['topk_ragged_indptr']
        assert indptr.tolist() == [0, 4, 9, 9, 9]
        assert len(seen['native']['topk_ragged_indices']) == indptr[-1]
    return dict(new_integration_source_contract=True, shared_buffer_unchanged=True,
                membership_padding_and_csr=True, default_off=True,
                native_order_replay='reuse completed 20261103 regression; not rerun')


def check_draft_positions():
    ns = extract('vllm/v1/worker/gpu/spec_decode/dflash/speculator.py',
        ['_prepare_dflash_inputs_kernel'],
        {'cp_local_slot': lambda pos, block, bs, rank, size, interleave, pad: block * bs + pos % bs})
    fn = ns['_prepare_dflash_inputs_kernel']
    cases = 0
    for width in (1, 3, 5):
        for rejected in range(6):
            mapping = torch.tensor([3, 0, 2, 1])
            positions = torch.cat([torch.arange(base, base+6) for base in (100, 200, 58990, 65520)])
            cu = torch.arange(5) * 6
            table = torch.arange(1, 4 * 4096 + 1).reshape(4, 4096)
            # One null block verifies the resident-context no-write rule.
            table[0, 100 // 16] = 0
            arrays = {name: torch.full((128,), -99, dtype=torch.int64) for name in (
                'out_input_ids_ptr', 'out_query_positions_ptr', 'out_query_start_loc_ptr',
                'out_seq_lens_ptr', 'out_query_slot_mapping_ptr', 'out_context_positions_ptr',
                'out_context_slot_mapping_ptr', 'out_sample_indices_ptr', 'out_sample_pos_ptr',
                'out_sample_idx_mapping_ptr', 'out_temperature_ptr', 'out_seeds_ptr')}
            args = {name: Ptr(value) for name, value in arrays.items()}
            args.update(target_positions_ptr=Ptr(positions), target_query_start_loc_ptr=Ptr(cu),
                idx_mapping_ptr=Ptr(mapping), last_sampled_ptr=Ptr(torch.tensor([40, 41, 42, 43])),
                next_prefill_tokens_ptr=Ptr(torch.tensor([50, 51, 52, 53])),
                num_sampled_ptr=Ptr(torch.full((4,), 6-rejected)),
                num_rejected_ptr=Ptr(torch.full((4,), rejected)),
                temperature_ptr=Ptr(torch.zeros(4)), seeds_ptr=Ptr(torch.arange(4)),
                block_table_ptr=Ptr(table), block_table_stride=4096,
                parallel_drafting_token_id=777, block_size=16, num_query_per_req=width,
                num_speculative_steps=width, max_num_reqs=4, max_num_tokens=32,
                max_model_len=65536, cp_rank=0, SAMPLE_FROM_ANCHOR=True,
                PAD_SLOT_ID=-1, CP_SIZE=1, CP_INTERLEAVE=1, BLOCK_SIZE=64)
            for req in range(4):
                tl.request = req
                fn(**args)
                last = positions[req*6 + 5 - rejected].item()
                lo, hi = req * width, (req + 1) * width
                assert arrays['out_query_positions_ptr'][lo:hi].tolist() == list(range(last+1, last+1+width))
                assert arrays['out_sample_pos_ptr'][lo:hi].tolist() == list(range(last+2, last+2+width))
                assert arrays['out_input_ids_ptr'][lo:hi].tolist() == [40 + mapping[req].item()] + [777]*(width-1)
                assert arrays['out_sample_idx_mapping_ptr'][lo:hi].tolist() == [mapping[req].item()]*width
                assert arrays['out_context_positions_ptr'][req*6 + 6-rejected:(req+1)*6].tolist() == [0]*rejected
                assert arrays['out_context_slot_mapping_ptr'][req*6 + 6-rejected:(req+1)*6].tolist() == [-1]*rejected
                assert arrays['out_seq_lens_ptr'][req] == last + 1 + width
            assert (arrays['out_query_slot_mapping_ptr'][4*width:32] == -1).all()
            # Null physical block is never writable, even for logically valid context.
            assert arrays['out_context_slot_mapping_ptr'][0] == -1
            cases += 1
    return dict(cases=cases, actual_source_positions=True, rejected_context_no_write=True,
                null_block_no_write=True, state_slot_isolation=True, cp_size=1,
                maximum_position_tested=65530)


if __name__ == '__main__':
    result = dict(acceptance=check_acceptance_and_state(), decode=check_decode_mapping(),
                  proposal_positions=check_draft_positions())
    print(json.dumps(result, indent=2))
    out = ROOT / 'local-evidence'
    out.mkdir(exist_ok=True)
    (out / 'cpu-integration.json').write_text(json.dumps(result, indent=2))
