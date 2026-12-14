"""CPU page bytes independently encode rows to catch naive reshape/mapping bugs."""
import unittest
import json
import hashlib
import importlib.util
import sys
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

import torch

from physical_kv import consumed_csr, read_packed_rows, read_consumed_cache, effective_bytes, logical_rows_from_mapping
import physical_kv_hook


class PhysicalKVTests(unittest.TestCase):
    def test_native_partition_uses_original_csr_offsets_and_never_reorders_operands(self):
        from canonical_native_attention import single_query_call
        q=torch.arange(8).reshape(4,1,2).float()
        output=torch.empty_like(q)
        cache=torch.zeros((1,4,584),dtype=torch.uint8)
        indices=torch.arange(12,dtype=torch.int32)
        pointers=torch.arange(5,dtype=torch.int32)*3
        sink=torch.ones(1)
        seen=[]
        def original(**kwargs):
            seen.append(kwargs)
            kwargs['output'].copy_(kwargs['q'])
        arguments=dict(q=q,output=output,swa_k_cache=cache,swa_ragged_indices=indices,
            swa_ragged_indptr=pointers,topk_ragged_indptr=None,attn_sink=sink,scale=0.125)
        single_query_call(original,arguments)
        self.assertTrue(torch.equal(q,output))
        self.assertEqual(len(seen),4)
        for row,item in enumerate(seen):
            self.assertIs(item['swa_k_cache'],cache)
            self.assertIs(item['swa_ragged_indices'],indices)
            self.assertIs(item['attn_sink'],sink)
            self.assertEqual(item['scale'],0.125)
            self.assertEqual(item['swa_ragged_indptr'].tolist(),[row*3,(row+1)*3])
            self.assertEqual(item['swa_ragged_indptr'].storage_offset(),row)
            self.assertIsNone(item['topk_ragged_indptr'])

    def test_native_partition_refuses_unqualified_graph_contexts(self):
        import canonical_native_attention
        module=SimpleNamespace(_hip_sparse_attn_decode=lambda **kwargs: None)
        with patch.dict(os.environ,DSV4_SINGLE_QUERY_NATIVE_DECODE='1',EAGER='0'):
            with self.assertRaises(RuntimeError):
                canonical_native_attention.install(module)
        with patch.dict(os.environ,DSV4_SINGLE_QUERY_NATIVE_DECODE='1',EAGER='1'):
            canonical_native_attention.install(module)
            with patch.object(torch.compiler,'is_compiling',return_value=True):
                with self.assertRaises(RuntimeError):
                    module._hip_sparse_attn_decode(q=torch.zeros(1,1,2))

    def test_partition_installs_inside_full_batch_operand_capture(self):
        import canonical_native_attention
        source=Path(__file__).parent/'physical_probe_hook'/'sitecustomize.py'
        namespace={}
        original_finders=list(sys.meta_path)
        calls=[]
        try:
            with patch('runpy.run_path',return_value={}), \
                    patch.dict(os.environ,DSV4_PHYSICAL_KV_DIR='test',
                               DSV4_CANONICAL_MOE_TP_REDUCE='0',DSV4_MOE_SUBSTAGE_DIR=''), \
                    patch.object(canonical_native_attention,'install',side_effect=lambda _:calls.append('partition')), \
                    patch.object(physical_kv_hook,'install',side_effect=lambda _:calls.append('capture')):
                exec(compile(source.read_text(),str(source),'exec'),namespace)
                loader=namespace['Loader'](SimpleNamespace(exec_module=lambda _:None))
                loader.exec_module(SimpleNamespace(__name__='vllm.models.deepseek_v4.amd.rdna.attention'))
        finally:
            sys.meta_path[:]=original_finders
        self.assertEqual(calls,['partition','capture'])

    def test_frozen_attention_compaction_preserves_payload_scales_and_csr_order(self):
        from native_attention_replay import compact_cache
        cache=torch.arange(2*4*584,dtype=torch.int64).to(torch.uint8).reshape(2,4,584)
        source=read_consumed_cache(cache,torch.tensor([7,1,7,4]),torch.tensor([0,2,4]),2)
        rebased,index,pointer=compact_cache(source)
        actual=read_consumed_cache(rebased,index,pointer,2)
        for name in ('data','scales'):
            self.assertTrue(torch.equal(actual[name][actual['csr_to_packet']],source[name][source['csr_to_packet']]))
        self.assertEqual(index.tolist(),[2,0,2,1])
        empty,index,pointer=compact_cache(None)
        self.assertEqual(len(read_consumed_cache(empty,index,pointer,1)['slots']),0)

    def test_frozen_attention_fp64_reference_includes_sink_and_not_unused_slots(self):
        from native_attention_replay import fp64_reference
        cache=torch.zeros((1,4,584),dtype=torch.uint8)
        # All448 FP8 dimensions=1, unit scales; rope=0. Q=0 gives scores0.
        cache.view(1,-1)[0,:448]=torch.ones(448,dtype=torch.float8_e4m3fn).view(torch.uint8)
        cache.view(1,-1)[0,4*576:4*576+8]=127
        packed=read_consumed_cache(cache,torch.tensor([0]),torch.tensor([0,1]),1)
        reference=fp64_reference(dict(swa=packed,compressed=None,q=torch.zeros((1,1,512)),
                                     scale=1.,sink=torch.zeros(1)),0)
        self.assertTrue(torch.equal(reference[0,:448],torch.full((448,),0.5,dtype=torch.float64)))
        self.assertTrue(torch.equal(reference[0,448:],torch.zeros(64,dtype=torch.float64)))

    def test_actual_packed_pages_scales_and_cross_block_slots(self):
        storage = bytearray(2 * 4 * 584)
        for slot in range(8):
            page, within = divmod(slot, 4)
            data = page * 4 * 584 + within * 576
            scale = page * 4 * 584 + 4 * 576 + within * 8
            storage[data:data + 576] = bytes([slot + 1]) * 576
            storage[scale:scale + 8] = bytes([100 + slot]) * 8
        cache = torch.frombuffer(storage, dtype=torch.uint8).reshape(2, 4, 584)
        packet = read_packed_rows(cache, [7, 1, 4])
        self.assertEqual(packet['data'][:, 0].tolist(), [8, 2, 5])
        self.assertEqual(packet['data'][:, -1].tolist(), [8, 2, 5])
        self.assertEqual(packet['scales'][:, 0].tolist(), [107, 101, 104])
        # A naive flattened cache-row view reads the wrong token region.
        self.assertNotEqual(cache.reshape(-1, 584)[1, :576].tolist(), packet['data'][1].tolist())

    def test_overallocated_csr_compares_consumed_prefix_only(self):
        indices = torch.tensor([5, 1, 5, -900, 999999])
        indptr = torch.tensor([0, 1, 3])
        selected, pointers = consumed_csr(indices, indptr, 8, 2)
        self.assertEqual(selected.tolist(), [5, 1, 5])
        cache = torch.zeros((2, 4, 584), dtype=torch.uint8)
        packet = read_consumed_cache(cache, indices, indptr, 2)
        self.assertEqual(packet['slots'].tolist(), [1, 5])
        self.assertEqual(packet['csr_to_packet'].tolist(), [1, 0, 1])

    def test_invalid_consumed_offsets_fail_closed(self):
        for indices, pointers in [([1], [0, 2]), ([8], [0, 1]), ([1], [0, 1, 0]), ([-1], [0, 1])]:
            with self.assertRaises(ValueError):
                consumed_csr(torch.tensor(indices), torch.tensor(pointers), 8)

    def test_independent_inverse_mapping_and_causal_bound(self):
        packet = read_consumed_cache(torch.zeros((3, 4, 584), dtype=torch.uint8),
            torch.tensor([8, 9, 4]), torch.tensor([0, 3]), 1)
        self.assertEqual(logical_rows_from_mapping(packet, torch.tensor([[2, 1]]),
            torch.tensor([0]), torch.tensor([4])), [[0, 1, 4]])
        with self.assertRaises(ValueError):
            logical_rows_from_mapping(packet, torch.tensor([[2, 1]]), torch.tensor([0]), torch.tensor([3]))

    def test_unused_scale_padding_is_not_a_false_mismatch(self):
        left = dict(data=torch.zeros((1, 576), dtype=torch.uint8),
                    scales=torch.zeros((1, 8), dtype=torch.uint8))
        right = {k: v.clone() for k, v in left.items()}
        right['scales'][0, 7] = 255
        self.assertTrue(torch.equal(effective_bytes(left), effective_bytes(right)))
        right['scales'][0, 6] = 1
        self.assertFalse(torch.equal(effective_bytes(left), effective_bytes(right)))

    def test_native_capture_observes_actual_operands_without_changing_result(self):
        cache = torch.zeros((1, 4, 584), dtype=torch.uint8)
        indices, indptr = torch.tensor([0, 1, 99999]), torch.tensor([0, 2])
        metadata = SimpleNamespace(num_decode_tokens=1, num_decodes=1,
            block_table=torch.tensor([[0]]), token_to_req_indices=torch.tensor([0]))
        sentinel = object()
        module = SimpleNamespace()

        def native(**kwargs):
            kwargs['output'].copy_(kwargs['q'] * 2)
            return sentinel

        class Attention:
            prefix = 'model.layers.0.attn'
            swa_cache_layer = SimpleNamespace(prefix='swa')
            compress_ratio = 1

            def forward_mqa(self, q, kv, positions, output):
                return module._hip_sparse_attn_decode(q=q, output=output,
                    swa_k_cache=cache, swa_ragged_indices=indices,
                    swa_ragged_indptr=indptr, swa_only=True, scale=1., attn_sink=None)

        module.DeepseekV4RDNAAttention = Attention
        module._hip_sparse_attn_decode = native
        module.get_forward_context = lambda: SimpleNamespace(attn_metadata={'swa': metadata})
        physical_kv_hook.install(module)
        physical_kv_hook._counts.clear()
        physical_kv_hook._bytes_written = 0
        physical_kv_hook._batch_context = dict(positions=torch.tensor([1]), input_ids=torch.tensor([5]),
            request_ids=['request0'], input_prefix_sha256=['independent-test-prefix'])
        with tempfile.TemporaryDirectory(dir='/tmp/kilo') as directory:
            path = Path(directory)
            physical_kv_hook._batch_context.update(directory=directory,
                control=dict(phase='First', layers=[0], max_per_layer=1),
                histories=[], boundaries=[0, 1], batch_sequence=1, prepared_ns=1)
            # A different client phase cannot relabel the already latched batch.
            (path / 'enabled.json').write_text(json.dumps(dict(phase='Wrong', layers=[0], max_per_layer=1)))
            q = torch.ones((1, 1, 512))
            output = torch.empty_like(q)
            with patch.dict(os.environ, DSV4_PHYSICAL_KV_DIR=directory), \
                    patch.object(torch.cuda, 'is_current_stream_capturing', return_value=False), \
                    patch.object(torch.distributed, 'get_rank', return_value=0):
                self.assertIs(Attention().forward_mqa(q, q, torch.tensor([1]), output), sentinel)
                self.assertTrue(torch.equal(output, q * 2))
                files = list(path.glob('native-*.pt'))
                self.assertEqual(len(files), 1)
                packet = torch.load(files[0], weights_only=True)
                self.assertEqual(packet['phase'], 'First')
                self.assertEqual(packet['capture_schema'], 2)
                self.assertTrue(torch.equal(packet['q'], q))
                self.assertTrue(torch.equal(packet['native_output'], output))
                self.assertEqual(packet['swa']['csr_indices'].tolist(), [0, 1])
                Attention().forward_mqa(q, q, torch.tensor([1]), output)
                self.assertEqual(len(list(path.glob('native-*.pt'))), 1)
                physical_kv_hook._batch_context['control'] = dict(
                    phase='Filtered', layers=[0], capture_positions=[99])
                self.assertIs(Attention().forward_mqa(q, q, torch.tensor([1]), output), sentinel)
                self.assertEqual(len(list(path.glob('native-*.pt'))), 1)

    def test_runner_latches_control_before_prepare_and_clones_cpu_inputs(self):
        with tempfile.TemporaryDirectory(dir='/tmp/kilo') as directory:
            path = Path(directory) / 'enabled.json'
            path.write_text(json.dumps(dict(phase='First')))

            class Runner:
                req_states = SimpleNamespace(all_token_ids=SimpleNamespace(
                    gpu=torch.tensor([[7, 8, 9]])))

                def prepare_attn(self, batch):
                    path.write_text(json.dumps(dict(phase='Second')))
                    return 'original-result'

            module = SimpleNamespace(GPUModelRunner=Runner)
            physical_kv_hook.install_runner(module)
            batch = SimpleNamespace(positions=torch.tensor([2]),
                input_ids=torch.tensor([9]), num_tokens=1,
                query_start_loc_np=torch.tensor([0, 1]),
                idx_mapping_np=[0], req_ids=['request0'])
            with patch.dict(os.environ, DSV4_PHYSICAL_KV_DIR=directory):
                self.assertEqual(Runner().prepare_attn(batch), 'original-result')
                saved = physical_kv_hook._batch_context
                self.assertEqual(saved['control']['phase'], 'First')
                self.assertEqual(saved['histories'][0]['accepted_prefix'], [7, 8])
                batch.positions.fill_(99)
                batch.input_ids.fill_(99)
                self.assertEqual(saved['positions'].tolist(), [2])
                self.assertEqual(saved['input_ids'].tolist(), [9])
                path.unlink()
                Runner().prepare_attn(batch)
                self.assertIsNone(physical_kv_hook._batch_context)

    def test_teacher_forcing_uses_native_target_only_trace_and_rejects_unknown_prompt(self):
        prompt = [7, 8]
        key = hashlib.sha256(json.dumps(prompt).encode()).hexdigest()
        with tempfile.TemporaryDirectory(dir='/tmp/kilo') as directory:
            path = Path(directory) / 'fixture.json'
            path.write_text(json.dumps(dict(by_prompt_sha256={key: dict(prompt_ids=prompt, token_ids=[9, 10])})))

            class Runner:
                rejection_sampler = None
                speculator = None
                sampler = SimpleNamespace(trace_replay_state=object())

                def prepare_attn(self, batch):
                    return None

                def add_requests(self, batch):
                    return batch.scheduled_new_reqs[0].sampling_params.trace_decode_token_ids

            with patch.dict(os.environ, DSV4_FORCE_HISTORY_FILE=str(path), DS_WIDTH='0'):
                physical_kv_hook.install_runner(SimpleNamespace(GPUModelRunner=Runner))
            request = SimpleNamespace(prefill_token_ids=prompt,
                sampling_params=SimpleNamespace(trace_decode_token_ids=None))
            batch = SimpleNamespace(scheduled_new_reqs=[request])
            self.assertEqual(Runner().add_requests(batch), [9, 10])
            request.prefill_token_ids = [999]
            with self.assertRaisesRegex(RuntimeError, 'Unknown'):
                Runner().add_requests(batch)
            request.req_id = '_sparse_mla_v2_warmup_decode_'
            request.sampling_params.trace_decode_token_ids = None
            with patch.dict(os.environ, DSV4_PHYSICAL_KV_DIR=directory):
                self.assertIsNone(Runner().add_requests(batch))
                (Path(directory) / 'enabled.json').write_text('{}')
                with self.assertRaisesRegex(RuntimeError, 'Unknown'):
                    Runner().add_requests(batch)
            request.prefill_token_ids = prompt
            runner = Runner()
            runner.speculator = object()
            with self.assertRaisesRegex(RuntimeError, 'speculator'):
                runner.add_requests(batch)

    def test_allocator_permutation_preserves_logical_consumed_rows(self):
        # Swap whole pages: unique physical-slot order reverses, logical order
        # and payloads must remain identical after CSR alignment.
        cache = torch.zeros((2, 2, 584), dtype=torch.uint8)
        pages = cache.view(2, -1)
        pages[0, :1152] = 17
        pages[1, :1152] = 29
        a = read_consumed_cache(cache, torch.tensor([0, 2, 1]), torch.tensor([0, 3]), 1)
        b = read_consumed_cache(cache.flip(0).contiguous(), torch.tensor([2, 0, 3]), torch.tensor([0, 3]), 1)
        self.assertFalse(torch.equal(effective_bytes(a), effective_bytes(b)))
        self.assertEqual(logical_rows_from_mapping(a, torch.tensor([[0, 1]]), torch.tensor([0]), torch.tensor([3])),
                         logical_rows_from_mapping(b, torch.tensor([[1, 0]]), torch.tensor([0]), torch.tensor([3])))
        self.assertTrue(torch.equal(effective_bytes(a)[a['csr_to_packet']], effective_bytes(b)[b['csr_to_packet']]))

    def test_stage_hook_clones_selected_rows_and_preserves_original_call(self):
        import target_stage_hook
        class Layer:
            layer_idx=0
            def _dump_debug_stage(self,stage,value):
                return 'original'
        target_stage_hook.install(SimpleNamespace(DeepseekV4DecoderLayer=Layer))
        with tempfile.TemporaryDirectory(dir='/tmp/kilo') as directory:
            physical_kv_hook._batch_context=dict(control=dict(phase='Test',stage_layers=[0],stage_positions=[1]),
                positions=torch.tensor([0,1]),input_ids=torch.tensor([7,8]),
                request_ids=['r'],histories=[],boundaries=[0,2],input_prefix_sha256=['a','b'],
                batch_sequence=1,prepared_ns=1)
            value=torch.arange(8).reshape(2,4)
            with patch.dict(os.environ,DSV4_STAGE_DIR=directory), \
                    patch.object(torch.cuda,'is_current_stream_capturing',return_value=False), \
                    patch.object(torch.distributed,'get_rank',return_value=0):
                physical_kv_hook._batch_context['control'].update(stage_names=[],
                    stage_names_by_layer={'0':['layer_input_hidden']})
                self.assertEqual(Layer()._dump_debug_stage('ffn_in',value),'original')
                self.assertEqual(list(Path(directory).glob('stage-*.pt')),[])
                self.assertEqual(Layer()._dump_debug_stage('layer_input_hidden',value),'original')
            packet=torch.load(next(Path(directory).glob('stage-*.pt')),weights_only=True)
            self.assertEqual(packet['selected_rows'],[1])
            self.assertTrue(torch.equal(packet['values'],value[1:]))
            self.assertTrue(torch.equal(value,torch.arange(8).reshape(2,4)))

    def test_stage_capture_budget_cannot_be_unbounded(self):
        import target_stage_hook
        self.assertEqual(target_stage_hook.stage_budget({}),16*1024**2)
        self.assertEqual(target_stage_hook.stage_budget({'stage_byte_cap':64*1024**2}),64*1024**2)
        for value in (0,-1,True,64*1024**2+1,'unbounded'):
            with self.assertRaises(ValueError):
                target_stage_hook.stage_budget({'stage_byte_cap':value})

    def test_residual_stage_policy_captures_prefill_and_unfiltered_focus_layer(self):
        with patch.dict(os.environ,ARM_OUT='/tmp/kilo'):
            from target_stage_client import stage_control
        original=stage_control(1)
        self.assertEqual(original['stage_layers'],[0,1,2])
        focused=stage_control(4,True)
        self.assertEqual(focused['stage_positions'],list(range(14)))
        self.assertEqual(focused['stage_layers'],list(range(9)))
        self.assertEqual(set(focused['stage_names_by_layer']),{str(i) for i in range(8)})
        self.assertNotIn('stage_names',focused)
        self.assertEqual(focused['layers'],[8])

    def test_focused_matrix_preserves_repeat_sequence_but_collects_only_missing_layer(self):
        with patch.dict(os.environ,ARM_OUT='/tmp/kilo'):
            from target_reference_client import capture_control
        control=capture_control('PrimesC4R1',4,True,10)
        self.assertEqual(control['layers'],[10])
        self.assertEqual(control['stage_layers'],list(range(11)))
        self.assertEqual(control['stage_names'],['layer_output'])
        self.assertEqual(control['stage_names_by_layer'],{'10':None})
        self.assertEqual(control['capture_positions'],[12,13,14,15,16])
        self.assertEqual(control['stage_byte_cap'],64*1024**2)
        other=capture_control('ArithmeticC4R0',4,True,10)
        self.assertNotIn('stage_layers',other)
        for focus in (-1,43):
            with self.assertRaises(ValueError):
                capture_control('PrimesC1R0',1,True,focus)

    def test_deferred_policy_removes_blocking_native_capture_and_covers_full_depth(self):
        with patch.dict(os.environ,ARM_OUT='/tmp/kilo'):
            from target_reference_client import capture_control
        control=capture_control('PrimesC4R1',4,True,10,True)
        self.assertEqual(control['layers'],[])
        self.assertEqual(control['stage_layers'],list(range(43)))
        self.assertEqual(control['stage_positions'],[13,14,16])
        self.assertTrue(control['stage_deferred'])
        self.assertEqual(control['stage_names_by_layer'],{'10':None})

    def test_deferred_packet_owns_snapshot_and_flushes_without_relabel_or_overwrite(self):
        import target_stage_hook
        with tempfile.TemporaryDirectory(dir='/tmp/kilo') as directory, \
                patch.object(target_stage_hook,'_pending',[]), \
                patch.object(target_stage_hook,'_pending_bytes',0), \
                patch.object(target_stage_hook,'_written',0):
            path=Path(directory)/'stage.pt'
            source=torch.arange(8).reshape(2,4).float()
            packet=dict(selected_rows=[1],phase='Old',batch_sequence=1)
            target_stage_hook.defer_packet(path,packet,source,64*1024)
            self.assertFalse(path.exists())
            with self.assertRaises(FileExistsError):
                target_stage_hook.defer_packet(path,packet,source,64*1024)
            source.fill_(999)
            target_stage_hook.flush_pending()
            saved=torch.load(path,weights_only=True)
            self.assertEqual(saved['values'].tolist(),[[4.,5.,6.,7.]])
            self.assertEqual(saved['phase'],'Old')
            self.assertEqual(saved['capture_mode'],'deferred_gpu_clone')
            self.assertEqual(target_stage_hook._pending_bytes,0)
            self.assertEqual(target_stage_hook._pending,[])
            with self.assertRaises(FileExistsError):
                target_stage_hook.defer_packet(path,packet,source,64*1024)
            with self.assertRaises(RuntimeError):
                target_stage_hook.defer_packet(Path(directory)/'other.pt',packet,source,1024)

    def test_deferred_packet_records_producer_stream_and_waits_only_at_flush(self):
        import target_stage_hook
        calls=[]
        class Source:
            is_cuda=True
            device='cuda:0'
            shape=(1,4)
            def __getitem__(self,index): return self
            def numel(self): return 4
            def element_size(self): return 4
            def detach(self): return self
            def clone(self):
                calls.append('clone')
                return torch.ones((1,4))
        ready=SimpleNamespace(record=lambda stream:calls.append(('record',stream.cuda_stream)),
                              synchronize=lambda:calls.append('synchronize'))
        with tempfile.TemporaryDirectory(dir='/tmp/kilo') as directory, \
                patch.object(target_stage_hook,'_pending',[]), \
                patch.object(target_stage_hook,'_pending_bytes',0), \
                patch.object(target_stage_hook,'_written',0), \
                patch.object(torch.cuda,'Event',return_value=ready), \
                patch.object(torch.cuda,'current_stream',return_value=SimpleNamespace(cuda_stream=7)):
            path=Path(directory)/'stage.pt'
            target_stage_hook.defer_packet(path,dict(selected_rows=[0]),Source(),64*1024)
            self.assertEqual(calls,['clone',('record',7)])
            self.assertFalse(path.exists())
            target_stage_hook.flush_pending()
            self.assertEqual(calls[-1],'synchronize')
            self.assertEqual(torch.load(path,weights_only=True)['capture_stream_id'],7)

    def test_deferred_discontiguous_rows_are_owned_and_budget_only_selected_rows(self):
        import target_stage_hook
        with tempfile.TemporaryDirectory(dir='/tmp/kilo') as directory, \
                patch.object(target_stage_hook,'_pending',[]), \
                patch.object(target_stage_hook,'_pending_bytes',0), \
                patch.object(target_stage_hook,'_written',0):
            source=torch.arange(4096).reshape(1024,4).float()
            expected=source[[0,2,3]].clone()
            path=Path(directory)/'stage.pt'
            target_stage_hook.defer_packet(path,dict(selected_rows=[0,2,3]),source,8192)
            self.assertEqual(target_stage_hook._pending_bytes,4096+3*4*4)
            source.fill_(-1)
            target_stage_hook.flush_pending()
            self.assertTrue(torch.equal(torch.load(path,weights_only=True)['values'],expected))

    def test_pending_stages_flush_before_next_prepare_and_control_relatch(self):
        import target_stage_hook
        calls=[]
        class Runner:
            def prepare_attn(self,batch):
                calls.append('prepare')
        physical_kv_hook.install_runner(SimpleNamespace(GPUModelRunner=Runner))
        with tempfile.TemporaryDirectory(dir='/tmp/kilo') as directory, \
                patch.dict(os.environ,DSV4_STAGE_DIR=directory,DSV4_PHYSICAL_KV_DIR=directory), \
                patch.object(target_stage_hook,'flush_pending',side_effect=lambda:calls.append('flush')):
            Runner().prepare_attn(SimpleNamespace())
        self.assertEqual(calls,['flush','prepare'])

    def test_stage_layer_filter_keeps_only_requested_boundaries(self):
        import target_stage_hook
        class Layer:
            layer_idx=7
            def _dump_debug_stage(self,stage,value):
                return 'original'
        target_stage_hook.install(SimpleNamespace(DeepseekV4DecoderLayer=Layer))
        with tempfile.TemporaryDirectory(dir='/tmp/kilo') as directory:
            batch=dict(control=dict(phase='Test',stage_layers=[7,8],stage_positions=[1],
                       stage_names_by_layer={'7':['layer_output']}),
                positions=torch.tensor([1]),input_ids=torch.tensor([7]),
                request_ids=['r'],histories=[],boundaries=[0,1],input_prefix_sha256=['a'],
                batch_sequence=1,prepared_ns=1)
            with patch.object(physical_kv_hook,'_batch_context',batch), \
                    patch.dict(os.environ,DSV4_STAGE_DIR=directory), \
                    patch.object(torch.cuda,'is_current_stream_capturing',return_value=False), \
                    patch.object(torch.distributed,'get_rank',return_value=0):
                layer=Layer()
                value=torch.ones((1,4))
                self.assertEqual(layer._dump_debug_stage('attn_in',value),'original')
                self.assertEqual(list(Path(directory).glob('stage-*.pt')),[])
                layer._dump_debug_stage('layer_output',value)
                layer.layer_idx=8
                layer._dump_debug_stage('attn_in',value)
                self.assertEqual(len(list(Path(directory).glob('stage-*.pt'))),2)

    def test_frozen_native_probe_detects_divergence_without_mutating_model_output(self):
        import moe_native_probe
        calls=[]
        def native(*args):
            calls.append(1)
            args[2].fill_(float(len(calls)))
        module=SimpleNamespace(ops=SimpleNamespace(moe_mxfp4_fp8_gemm_rdna2=native))
        moe_native_probe.install(module)
        output=torch.zeros((2,2))
        args=[torch.ones(2,2),torch.ones(1),output,torch.ones(1),torch.ones(1),
              torch.empty(0),torch.tensor([0]),torch.tensor([0]),torch.tensor([1]),1,1,False,0]
        with tempfile.TemporaryDirectory(dir='/tmp/kilo') as directory, \
                patch.dict(os.environ,DSV4_MOE_PROBE_DIR=directory), \
                patch.object(moe_native_probe,'context',dict(layer=0)), \
                patch.object(moe_native_probe,'_count',0):
            module.ops.moe_mxfp4_fp8_gemm_rdna2(*args)
            packet=json.loads(next(Path(directory).glob('native-*.json')).read_text())
            self.assertTrue(packet['model_output_unchanged'])
            self.assertEqual(len(packet['repeats']),8)
            self.assertTrue(all(r['bf16_differing']==4 for r in packet['repeats']))
            self.assertTrue(torch.equal(output,torch.ones_like(output)))
        with torch.inference_mode():
            inference_tensor=torch.ones(2)
            self.assertIsNone(moe_native_probe.version(inference_tensor))

    def test_moe_substage_capture_preserves_fp8_bytes(self):
        import moe_substage_probe
        import moe_native_probe
        import target_stage_hook
        value=torch.tensor([[1.,2.],[3.,4.]]).to(torch.float8_e4m3fn)
        batch=dict(control=dict(phase='Test',stage_positions=[1]),positions=torch.tensor([0,1]),
            input_ids=torch.tensor([7,8]),request_ids=['r'],histories=[],boundaries=[0,2],
            input_prefix_sha256=['a','b'],batch_sequence=1)
        with tempfile.TemporaryDirectory(dir='/tmp/kilo') as directory, \
                patch.dict(os.environ,DSV4_MOE_SUBSTAGE_DIR=directory), \
                patch.object(moe_native_probe,'context',dict(batch_sequence=1)), \
                patch.object(physical_kv_hook,'_batch_context',batch), \
                patch.object(target_stage_hook,'_pending',[]), \
                patch.object(target_stage_hook,'_pending_bytes',0), \
                patch.object(target_stage_hook,'_written',0):
            moe_substage_probe.capture('quantized',value)
            self.assertEqual(list(Path(directory).glob('*.pt')),[])
            target_stage_hook.flush_pending()
            packet=torch.load(next(Path(directory).glob('*.pt')),weights_only=True)
            self.assertEqual(packet['values'].dtype,value.dtype)
            self.assertTrue(torch.equal(packet['values'].view(torch.uint8),value.view(torch.uint8)[1:]))

    def test_probe_context_activates_only_at_configured_focus_layer(self):
        import target_stage_hook
        import moe_native_probe
        class Layer:
            layer_idx=5
            def _dump_debug_stage(self,stage,value):
                return 'original'
        target_stage_hook.install(SimpleNamespace(DeepseekV4DecoderLayer=Layer))
        batch=dict(control=dict(phase='Test',stage_layers=list(range(33)),stage_positions=[1],
                   stage_names_by_layer={'32':['layer_output']},moe_probe_layer=32),
            positions=torch.tensor([1]),input_ids=torch.tensor([7]),
            request_ids=['r'],histories=[],boundaries=[0,1],input_prefix_sha256=['a'],
            batch_sequence=1,prepared_ns=1)
        with tempfile.TemporaryDirectory(dir='/tmp/kilo') as directory, \
                patch.object(physical_kv_hook,'_batch_context',batch), \
                patch.dict(os.environ,DSV4_STAGE_DIR=directory,DSV4_MOE_SUBSTAGE_DIR=directory), \
                patch.object(moe_native_probe,'context',None), \
                patch.object(torch.cuda,'is_current_stream_capturing',return_value=False), \
                patch.object(torch.distributed,'get_rank',return_value=0):
            layer=Layer()
            value=torch.ones((1,4))
            layer._dump_debug_stage('ffn_in',value)
            self.assertIsNone(moe_native_probe.context)
            layer.layer_idx=32
            layer._dump_debug_stage('ffn_in',value)
            self.assertEqual(moe_native_probe.context['layer'],32)
            self.assertEqual(moe_native_probe.context['batch_sequence'],1)
            layer._dump_debug_stage('ffn_out',value)
            self.assertIsNone(moe_native_probe.context)

    def test_probe_context_defaults_to_layer_zero_without_control_field(self):
        import target_stage_hook
        import moe_native_probe
        class Layer:
            layer_idx=0
            def _dump_debug_stage(self,stage,value):
                return 'original'
        target_stage_hook.install(SimpleNamespace(DeepseekV4DecoderLayer=Layer))
        batch=dict(control=dict(phase='Test',stage_layers=[0],stage_positions=[1],stage_names=[]),
            positions=torch.tensor([1]),input_ids=torch.tensor([7]),
            request_ids=['r'],histories=[],boundaries=[0,1],input_prefix_sha256=['a'],
            batch_sequence=2,prepared_ns=1)
        with tempfile.TemporaryDirectory(dir='/tmp/kilo') as directory, \
                patch.object(physical_kv_hook,'_batch_context',batch), \
                patch.dict(os.environ,DSV4_STAGE_DIR=directory,DSV4_MOE_PROBE_DIR=directory), \
                patch.object(moe_native_probe,'context',None), \
                patch.object(torch.cuda,'is_current_stream_capturing',return_value=False), \
                patch.object(torch.distributed,'get_rank',return_value=0):
            Layer()._dump_debug_stage('ffn_in',torch.ones((1,4)))
            self.assertEqual(moe_native_probe.context['layer'],0)

    def test_moe_substage_capture_labels_active_context_layer(self):
        import moe_substage_probe
        import moe_native_probe
        import target_stage_hook
        value=torch.tensor([[1.,2.],[3.,4.]])
        batch=dict(control=dict(phase='Test',stage_positions=[1]),positions=torch.tensor([0,1]),
            input_ids=torch.tensor([7,8]),request_ids=['r'],histories=[],boundaries=[0,2],
            input_prefix_sha256=['a','b'],batch_sequence=1)
        with tempfile.TemporaryDirectory(dir='/tmp/kilo') as directory, \
                patch.dict(os.environ,DSV4_MOE_SUBSTAGE_DIR=directory), \
                patch.object(moe_native_probe,'context',dict(batch_sequence=1,layer=32)), \
                patch.object(physical_kv_hook,'_batch_context',batch), \
                patch.object(target_stage_hook,'_pending',[]), \
                patch.object(target_stage_hook,'_pending_bytes',0), \
                patch.object(target_stage_hook,'_written',0):
            moe_substage_probe.capture('router_output',value)
            target_stage_hook.flush_pending()
            packet=torch.load(next(Path(directory).glob('*.pt')),weights_only=True)
            self.assertEqual(packet['layer'],32)
        with tempfile.TemporaryDirectory(dir='/tmp/kilo') as directory, \
                patch.dict(os.environ,DSV4_MOE_SUBSTAGE_DIR=directory), \
                patch.object(moe_native_probe,'context',dict(batch_sequence=1)), \
                patch.object(physical_kv_hook,'_batch_context',batch), \
                patch.object(target_stage_hook,'_pending',[]), \
                patch.object(target_stage_hook,'_pending_bytes',0), \
                patch.object(target_stage_hook,'_written',0):
            moe_substage_probe.capture('router_output',value)
            target_stage_hook.flush_pending()
            packet=torch.load(next(Path(directory).glob('*.pt')),weights_only=True)
            self.assertEqual(packet['layer'],0)

    def test_native_substage_skips_non_token_major_gemm_args(self):
        import moe_substage_probe
        import moe_native_probe
        import target_stage_hook
        batch=dict(control=dict(phase='Test',stage_positions=[0]),positions=torch.arange(13),
            input_ids=torch.arange(13),request_ids=['r'],histories=[],boundaries=[0,13],
            input_prefix_sha256=['a']*13,batch_sequence=1)
        active=dict(batch_sequence=1,layer=32,positions=list(range(13)))
        with tempfile.TemporaryDirectory(dir='/tmp/kilo') as directory, \
                patch.dict(os.environ,DSV4_MOE_SUBSTAGE_DIR=directory), \
                patch.object(moe_native_probe,'context',active), \
                patch.object(physical_kv_hook,'_batch_context',batch), \
                patch.object(target_stage_hook,'_pending',[]), \
                patch.object(target_stage_hook,'_pending_bytes',0), \
                patch.object(target_stage_hook,'_written',0):
            moe_substage_probe.capture_native([torch.ones(4096),torch.ones(1),torch.ones(4096)])
            target_stage_hook.flush_pending()
            self.assertEqual(list(Path(directory).glob('*.pt')),[])
            moe_substage_probe.capture_native([torch.ones(13,4096),torch.ones(13,1),torch.ones(13,4096)])
            target_stage_hook.flush_pending()
            packet=torch.load(next(Path(directory).glob('*.pt')),weights_only=True)
            self.assertEqual(packet['layer'],32)

    def test_collective_reproducer_creates_missing_substage_directory(self):
        import moe_substage_probe
        import moe_native_probe
        class Coordinator:
            world_size=4
            def all_reduce(self,value):
                return value
        ParallelState=SimpleNamespace(__name__='vllm.distributed.parallel_state',GroupCoordinator=Coordinator)
        moe_substage_probe.install(ParallelState)
        batch=dict(control=dict(phase='Test',stage_positions=[13]),positions=torch.tensor([0]),
            input_ids=torch.tensor([7]),request_ids=['r'],histories=[],boundaries=[0,1],
            input_prefix_sha256=['a'],batch_sequence=1)
        with tempfile.TemporaryDirectory(dir='/tmp/kilo') as directory, \
                patch.dict(os.environ,DSV4_MOE_SUBSTAGE_DIR=directory,DSV4_MOE_COLLECTIVE_REPRO='1'), \
                patch.object(moe_native_probe,'context',dict(batch_sequence=1,layer=32,positions=[13])), \
                patch.object(physical_kv_hook,'_batch_context',batch), \
                patch.object(torch.distributed,'get_rank',return_value=0):
            Coordinator().all_reduce(torch.zeros(1,4))
            path=Path(directory)/'collective-reproducer-r0.json'
            self.assertTrue(path.exists())
            self.assertEqual(json.loads(path.read_text())[0]['exact_sum'],2.)

    def test_attention_internal_stage_capture_is_layer_scoped(self):
        import target_stage_hook
        class Attention:
            _debug_layer_idx=8
            def _dump_debug_stage(self,stage,value):
                return 'original'
            def _dump_debug_rank_stage(self,stage,value):
                return 'original'
        target_stage_hook.install_attention(SimpleNamespace(DeepseekV4RDNAAttention=Attention))
        batch=dict(control=dict(phase='Test',stage_layers=[8],stage_positions=[0],
                   stage_names_by_layer={'8':None}),
            positions=torch.tensor([0]),input_ids=torch.tensor([7]),
            request_ids=['r'],histories=[],boundaries=[0,1],input_prefix_sha256=['a'],
            batch_sequence=1,prepared_ns=1)
        with tempfile.TemporaryDirectory(dir='/tmp/kilo') as directory, \
                patch.object(physical_kv_hook,'_batch_context',batch), \
                patch.dict(os.environ,DSV4_STAGE_DIR=directory), \
                patch.object(target_stage_hook,'_pending',[]), \
                patch.object(target_stage_hook,'_pending_bytes',0), \
                patch.object(target_stage_hook,'_written',0), \
                patch.object(torch.cuda,'is_current_stream_capturing',return_value=False), \
                patch.object(torch.distributed,'get_rank',return_value=0):
            attention=Attention()
            value=torch.ones((2,4))
            attention._dump_debug_stage('mqa_out',value)
            target_stage_hook.flush_pending()
            packets=list(Path(directory).glob('*.pt'))
            self.assertEqual(len(packets),1)
            packet=torch.load(packets[0],weights_only=True)
            self.assertEqual(packet['layer'],8)
            self.assertEqual(packet['stage'],'mqa_out')
            attention._debug_layer_idx=5
            attention._dump_debug_stage('mqa_out',value)
            target_stage_hook.flush_pending()
            self.assertEqual(len(list(Path(directory).glob('*.pt'))),1)

    def test_focused_control_sets_probe_layer_only_with_substage_dir(self):
        with patch.dict(os.environ,ARM_OUT='/tmp/kilo'):
            from target_reference_client import capture_control
        plain=capture_control('PrimesC4R1',4,True,32)
        self.assertNotIn('moe_probe_layer',plain)
        with patch.dict(os.environ,DSV4_MOE_SUBSTAGE_DIR='/tmp/kilo'):
            focused=capture_control('PrimesC4R1',4,True,32)
        self.assertEqual(focused['moe_probe_layer'],32)
        self.assertEqual(focused['layers'],[32])

    def test_router_loader_does_not_invoke_attention_patcher(self):
        path=Path(__file__).parent/'physical_probe_hook/sitecustomize.py'
        spec=importlib.util.spec_from_file_location('probe_loader_test',path)
        loaded=importlib.util.module_from_spec(spec)
        previous=list(sys.meta_path)
        class Gate:
            def forward(self,x):
                return x
        original=Gate.forward
        try:
            with patch.dict(os.environ,DSV4_PHYSICAL_KV_DIR='/tmp/kilo/unused',
                            DSV4_MOE_SUBSTAGE_DIR='/tmp/kilo/unused'):
                spec.loader.exec_module(loaded)
                module=SimpleNamespace(__name__='vllm.model_executor.layers.fused_moe.router.gate_linear',GateLinear=Gate)
                loaded.Loader(SimpleNamespace(exec_module=lambda module:None)).exec_module(module)
                self.assertIs(Gate.forward.__wrapped__,original)
        finally:
            sys.meta_path[:]=previous

    def test_canonical_rank_sum_preserves_bf16_and_is_batch_invariant(self):
        import canonical_moe_reduce
        for rows in (1,4,13):
            contributions=[torch.full((rows,8),v,dtype=torch.bfloat16) for v in (256.,1.,-256.,1.)]
            gathered=torch.cat(contributions)
            saved=gathered.clone()
            result=canonical_moe_reduce.ordered_sum(gathered,rows,4)
            self.assertEqual(result.dtype,torch.bfloat16)
            self.assertTrue(torch.equal(result,torch.ones_like(result)))
            self.assertTrue(torch.equal(gathered,saved))
        with patch.dict(os.environ,DSV4_CANONICAL_MOE_TP_REDUCE='0'):
            self.assertFalse(canonical_moe_reduce.enabled())
        with patch.dict(os.environ,DSV4_CANONICAL_MOE_TP_REDUCE='1',EAGER='0'):
            with self.assertRaisesRegex(RuntimeError,'eager-only'):
                canonical_moe_reduce.enabled()

    def test_canonical_reduce_is_moe_scoped_and_does_not_mutate_input(self):
        import canonical_moe_reduce
        class Group:
            world_size=4
            rank_in_group=0
            def all_reduce(self,value):
                if value.dtype==torch.int32:
                    rows=value.shape[0]//4
                    return torch.cat([torch.full((rows,value.shape[1]),v,dtype=torch.bfloat16).view(torch.int16).to(torch.int32) for v in (256.,1.,-256.,1.)])
                return value*99
            def all_gather(self,value,dim):
                raise AssertionError('Unsafe gfx1030 GPU all-gather must not be used')
        with patch.dict(os.environ,DSV4_CANONICAL_MOE_TP_REDUCE='1',EAGER='1'):
            canonical_moe_reduce.install_group(SimpleNamespace(GroupCoordinator=Group))
            value=torch.ones((4,8),dtype=torch.bfloat16)
            with patch.object(canonical_moe_reduce,'_active',0):
                self.assertTrue(torch.equal(Group().all_reduce(value),value*99))
            with patch.object(canonical_moe_reduce,'_active',1):
                self.assertTrue(torch.equal(Group().all_reduce(value),value))
            self.assertTrue(torch.equal(value,torch.ones_like(value)))

    def test_bf16_bit_transport_preserves_all_65536_patterns(self):
        encoded=torch.arange(-32768,32768,dtype=torch.int32)
        original=encoded.to(torch.int16).view(torch.bfloat16)
        transported=original.view(torch.int16).to(torch.int32)
        reconstructed=transported.to(torch.int16).view(torch.bfloat16)
        self.assertTrue(torch.equal(original.view(torch.int16),reconstructed.view(torch.int16)))

    def test_fp32_rank_sum_preserves_fp32_order_without_bf16_rounding(self):
        import canonical_moe_reduce
        for rows in (1,4,13):
            gathered=torch.cat([torch.full((rows,8),v,dtype=torch.float32) for v in (16777216.,1.,-16777216.,1.)])
            output=canonical_moe_reduce.ordered_sum(gathered,rows,4)
            self.assertEqual(output.dtype,torch.float32)
            self.assertTrue(torch.equal(output,torch.ones_like(output)))

    def test_attention_scope_uses_rdna_prefix_and_restores_depth(self):
        import canonical_moe_reduce
        class Attention:
            prefix='model.layers.2.attn'
            def _o_proj(self,value,positions):
                self.scope=list(canonical_moe_reduce._scope)
                return value
        with patch.dict(os.environ,DSV4_CANONICAL_ATTN_TP_REDUCE='1',EAGER='1'), \
                patch.object(torch.cuda,'is_current_stream_capturing',return_value=False):
            canonical_moe_reduce.install_attention(SimpleNamespace(DeepseekV4RDNAAttention=Attention))
            attention=Attention()
            value=torch.ones(2)
            self.assertIs(attention._o_proj(value,None),value)
            self.assertEqual(attention.scope[-1],('attention',2))
            self.assertEqual(canonical_moe_reduce._active,0)
            attention.prefix='unknown'
            with self.assertRaises((IndexError,ValueError)):
                attention._o_proj(value,None)
            self.assertEqual(canonical_moe_reduce._active,0)

    def test_attention_collective_probe_skips_unarmed_startup(self):
        """Warmup may reduce values, but must not capture or run probe collectives."""
        import canonical_moe_reduce
        import physical_kv_hook
        class Group:
            world_size=4
            rank_in_group=0
            def all_reduce(self,value):
                self.calls.append(value.dtype)
                return value
        with patch.dict(os.environ,DSV4_CANONICAL_MOE_TP_REDUCE='1',
                        DSV4_ATTN_COLLECTIVE_PROBE='1',EAGER='1'), \
                patch.object(canonical_moe_reduce,'_active',1), \
                patch.object(canonical_moe_reduce,'_scope',[('attention',2)]), \
                patch.object(canonical_moe_reduce,'_attention_repro',False), \
                patch.object(physical_kv_hook,'_batch_context',None):
            canonical_moe_reduce.install_group(SimpleNamespace(GroupCoordinator=Group))
            group=Group()
            group.calls=[]
            value=torch.ones((4,8),dtype=torch.float32)
            self.assertTrue(torch.equal(group.all_reduce(value),value))
            self.assertEqual(group.calls,[torch.int32])
            self.assertFalse(canonical_moe_reduce._attention_repro)

    def test_stage_error_metrics_do_not_hide_zero_reference_changes(self):
        from analyze_target_stages import difference
        result=difference(torch.tensor([0.,2.,-4.]),torch.tensor([1.,3.,-4.]))
        self.assertFalse(result['equal'])
        self.assertEqual(result['max_abs'],1.)
        self.assertEqual(result['max_relative_nonzero_reference'],0.5)
        self.assertEqual(result['relative_to_reference_max'],0.25)
        self.assertEqual(result['zero_reference_nonzero_candidate'],1)

    def test_corrected_reference_matrix_covers_both_geometries_without_natural_claim(self):
        with tempfile.TemporaryDirectory(dir='/tmp/kilo') as directory, \
                patch.dict(os.environ, ARM_OUT=directory):
            import target_reference_client as client
            root=Path(directory)
            fixture=root/'fixtures.json'
            fixture.write_text(json.dumps(dict(by_prompt_sha256={name: dict(
                label=name,prompt_ids=[7],token_ids=[9]) for name in ('Primes','Arithmetic')})))
            physical=root/'physical'
            physical.mkdir()
            stages=root/'stages'
            stages.mkdir()
            for ordinal in range(12):
                (physical/('native-'+str(ordinal)+'.pt')).touch()
            for layer in range(43):
                (stages/('stage-L%d-layer_output-b1.pt'%layer)).touch()
            observed=[]
            def request(prompt,count):
                observed.append(json.loads((physical/'enabled.json').read_text()))
                self.assertEqual((prompt,count),([7],1))
                return dict(token_ids=[9])
            with patch.dict(os.environ,DSV4_FORCE_HISTORY_FILE=str(fixture),
                            DSV4_PHYSICAL_KV_DIR=str(physical),DSV4_STAGE_DIR=str(stages),
                            DSV4_REFERENCE_MATRIX='1'), \
                    patch.object(client,'OUT',root),patch.object(client,'request',request):
                client.main()
            result=json.loads((root/'target-reference-outputs.json').read_text())
            self.assertEqual(len(result['outputs']),8)
            self.assertEqual({row['concurrency'] for row in result['outputs']},{1,4})
            self.assertEqual(len(observed),20)
            self.assertTrue(all(row['capture_positions']==[12,13,16] for row in observed))
            staged=[row for row in observed if 'stage_layers' in row]
            self.assertEqual(len(staged),10)
            self.assertTrue(any(row['phase']=='PrimesC4R1' for row in staged))
            self.assertTrue(all(row['stage_byte_cap']==64*1024**2 for row in staged))
            self.assertTrue(all(row['stage_positions']==[13,14,15,16] for row in staged))
            self.assertIn('NOT natural',result['qualification'])
            self.assertFalse((physical/'enabled.json').exists())


if __name__ == '__main__':
    unittest.main()
