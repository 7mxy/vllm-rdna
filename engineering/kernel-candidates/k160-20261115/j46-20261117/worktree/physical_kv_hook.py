"""Bounded native attention-operand capture, not an equivalence verdict.

Reads actual Q/cache/CSR operands at the native entry. It does not inspect or
reimplement the logical commit helper. Compare subsequent-cycle committed
history against separately executed target-only histories before qualification.
"""
import collections
import functools
import json
import os
from pathlib import Path
import re
import hashlib
import time

import torch

from physical_kv import read_consumed_cache

_context = None
_counts = collections.Counter()
_bytes_written = 0
_batch_context = None
_batch_sequence = 0


def install_runner(module):
    original = module.GPUModelRunner.prepare_attn
    forcing_file = os.environ.get('DSV4_FORCE_HISTORY_FILE')
    if forcing_file:
        if os.environ.get('DS_WIDTH') != '0':
            raise RuntimeError('Teacher-forced reference must disable speculation')
        fixtures = json.loads(Path(forcing_file).read_text())
        original_add = module.GPUModelRunner.add_requests

        @functools.wraps(original_add)
        def add_requests(self, scheduler_output):
            if self.rejection_sampler is not None or self.speculator is not None:
                raise RuntimeError('Teacher-forced reference unexpectedly has a speculator')
            if self.sampler is None or self.sampler.trace_replay_state is None:
                raise RuntimeError('Teacher-forced reference requires native trace replay')
            for request in scheduler_output.scheduled_new_reqs:
                # The runtime exercises normal request/sampler plumbing during
                # startup warmup. Leave only its known internal IDs unforced,
                # and only before a diagnostic client has armed capture.
                directory = os.environ.get('DSV4_PHYSICAL_KV_DIR')
                if (getattr(request, 'req_id', '').startswith((
                        '_sparse_mla_v2_warmup', '_v2_mixed_warmup', '_warmup_'))
                        and directory and not (Path(directory) / 'enabled.json').exists()):
                    continue
                prompt = request.prefill_token_ids
                key = hashlib.sha256(json.dumps(prompt).encode()).hexdigest()
                fixture = fixtures['by_prompt_sha256'].get(key)
                if fixture is None or prompt != fixture['prompt_ids']:
                    raise RuntimeError('Unknown teacher-forced reference prompt')
                # Use the runtime's existing target-only TraceReplayState. Do
                # not change logits, attention, KV allocation or cache updates.
                request.sampling_params.trace_decode_token_ids = list(fixture['token_ids'])
            return original_add(self, scheduler_output)

        module.GPUModelRunner.add_requests = add_requests

    @functools.wraps(original)
    def prepare(self, input_batch, *args, **kwargs):
        global _batch_context, _batch_sequence
        if os.environ.get('DSV4_STAGE_DIR'):
            from target_stage_hook import flush_pending
            flush_pending()
        # Latch once BEFORE preparing this forward. A client phase change may
        # not enable/disable or relabel individual layers of an in-flight batch.
        _batch_context = None
        directory = os.environ.get('DSV4_PHYSICAL_KV_DIR')
        control_path = Path(directory) / 'enabled.json' if directory else None
        try:
            control = json.loads(control_path.read_text()) if control_path else None
        except FileNotFoundError:
            control = None
        result = original(self, input_batch, *args, **kwargs)
        if control is None:
            return result
        positions = input_batch.positions[:input_batch.num_tokens].detach().cpu().clone()
        ids = input_batch.input_ids[:input_batch.num_tokens].detach().cpu().clone()
        boundaries = input_batch.query_start_loc_np.tolist()
        prefix_sha = []
        histories = []
        for req, (start, end) in enumerate(zip(boundaries, boundaries[1:])):
            slot = int(input_batch.idx_mapping_np[req])
            base = int(positions[start])
            history = self.req_states.all_token_ids.gpu[slot, :base].detach().cpu().tolist()
            histories.append(dict(request_id=input_batch.req_ids[req], request_slot=slot,
                                  cycle_base=base, accepted_prefix=history))
            current = ids[start:end].tolist()
            prefix_sha.extend(hashlib.sha256(json.dumps(history + current[:i]).encode()).hexdigest()
                              for i in range(end - start))
        _batch_sequence += 1
        _batch_context = dict(request_ids=list(input_batch.req_ids), positions=positions,
            input_ids=ids, input_prefix_sha256=prefix_sha, histories=histories,
            boundaries=boundaries, directory=directory, control=control,
            batch_sequence=_batch_sequence, prepared_ns=time.monotonic_ns())
        return result

    module.GPUModelRunner.prepare_attn = prepare


def install(module):
    original_forward = module.DeepseekV4RDNAAttention.forward_mqa
    original_native = module._hip_sparse_attn_decode

    @functools.wraps(original_forward)
    def forward(self, q, kv, positions, output):
        global _context
        if torch.compiler.is_compiling() or torch.cuda.is_current_stream_capturing():
            return original_forward(self, q, kv, positions, output)
        batch = _batch_context
        if batch is None:
            return original_forward(self, q, kv, positions, output)
        directory, control = batch['directory'], batch['control']
        wanted = control.get('capture_positions')
        if wanted is not None and not set(batch['positions'].tolist()).intersection(wanted):
            return original_forward(self, q, kv, positions, output)
        match = re.search(r'(?:^|\.)layers\.(\d+)(?:\.|$)', self.prefix)
        rank = torch.distributed.get_rank()
        if not match or rank not in control.get('ranks', [0]):
            return original_forward(self, q, kv, positions, output)
        layer = int(match.group(1))
        if layer >= control.get('target_layers', 43):
            # DSpark's neural draft layers use target-depth+i in their prefix.
            return original_forward(self, q, kv, positions, output)
        if control.get('layers') is not None and layer not in control['layers']:
            return original_forward(self, q, kv, positions, output)
        key = (control['phase'], self.prefix, rank)
        if _counts[key] >= control.get('max_per_layer', 4):
            return original_forward(self, q, kv, positions, output)
        metadata = module.get_forward_context().attn_metadata
        if not isinstance(metadata, dict):
            return original_forward(self, q, kv, positions, output)
        swa = metadata[self.swa_cache_layer.prefix]
        if swa.num_decode_tokens == 0:
            return original_forward(self, q, kv, positions, output)
        previous = _context
        _context = dict(directory=directory, control=control, key=key,
            layer=layer, prefix=self.prefix, rank=rank, positions=positions,
            swa=swa, mla=metadata.get(self.prefix), compress_ratio=self.compress_ratio)
        try:
            return original_forward(self, q, kv, positions, output)
        finally:
            _context = previous

    @functools.wraps(original_native)
    def native(*args, **kwargs):
        global _bytes_written
        if _context is None:
            return original_native(*args, **kwargs)
        if args:
            raise RuntimeError('Native physical capture expects reviewed keyword contract')
        context = _context
        q = kwargs['q']
        n = q.shape[0]
        packet = dict(layer=context['layer'], prefix=context['prefix'],
            native_partition_policy='single_query' if os.environ.get('DSV4_SINGLE_QUERY_NATIVE_DECODE')=='1' else 'batch_adaptive',
            q_stride=list(q.stride()),output_stride=list(kwargs['output'].stride()),
            stream_id=int(torch.cuda.current_stream(q.device).cuda_stream) if q.is_cuda else None,
            rank=context['rank'], phase=context['control']['phase'],
            compress_ratio=context['compress_ratio'], positions=context['positions'][:n].detach().cpu(),
            q=q.detach().cpu(), swa=read_consumed_cache(kwargs['swa_k_cache'],
                kwargs['swa_ragged_indices'], kwargs['swa_ragged_indptr'], n),
            scale=kwargs['scale'], scope='Actual consumed physical KV before native attention, not logical/physical commit equivalence')
        if _batch_context is None or not torch.equal(_batch_context['positions'][:n], packet['positions']):
            raise RuntimeError('Physical snapshot lacks matched actual input-batch identity')
        packet.update(capture_schema=2, batch_sequence=_batch_context['batch_sequence'],
            prepared_ns=_batch_context['prepared_ns'], native_entry_ns=time.monotonic_ns(),
            histories=_batch_context['histories'], query_boundaries=_batch_context['boundaries'],
            stream=int(torch.cuda.current_stream(q.device).cuda_stream) if q.is_cuda else None,
            stream_capturing=False)
        swa = context['swa']
        positions = packet['positions']
        # Snapshot only logical block columns potentially visible at these
        # positions, not overallocated null/uninitialized table tails.
        swa_blocks = int(positions.max()) // kwargs['swa_k_cache'].shape[1] + 1
        packet['swa_block_table'] = swa.block_table[:swa.num_decodes, :swa_blocks].detach().cpu()
        packet['token_to_request'] = swa.token_to_req_indices[:n].detach().cpu()
        packet['request_ids'] = [_batch_context['request_ids'][int(i)] for i in packet['token_to_request']]
        packet['input_ids'] = _batch_context['input_ids'][:n]
        packet['input_prefix_sha256'] = _batch_context['input_prefix_sha256'][:n]
        if kwargs['attn_sink'] is not None:
            packet['sink'] = kwargs['attn_sink'].detach().cpu()
        if not kwargs['swa_only']:
            packet['compressed'] = read_consumed_cache(kwargs['kv_cache'],
                kwargs['topk_ragged_indices'], kwargs['topk_ragged_indptr'], n)
            mla = context['mla']
            ratio = context['compress_ratio']
            compressed_blocks = int(positions.max()) // (kwargs['kv_cache'].shape[1] * ratio) + 1
            packet['compressed_block_table'] = mla.block_table[:swa.num_decodes, :compressed_blocks].detach().cpu()
        result = original_native(*args, **kwargs)
        packet['native_output'] = kwargs['output'].detach().cpu()
        ordinal = _counts[context['key']]
        path = Path(context['directory']) / ('native-r%d-L%d-%s-%d.pt' % (
            context['rank'], context['layer'], context['control']['phase'], ordinal))
        if not re.fullmatch(r'[A-Za-z0-9]+', context['control']['phase']):
            raise ValueError('Physical capture phase must be alphanumeric')
        if _bytes_written >= 20 * 1024**2:
            raise RuntimeError('Per-worker physical capture byte budget reached')
        with path.open('xb') as stream:
            torch.save(packet, stream)
        _bytes_written += path.stat().st_size
        _counts[context['key']] += 1
        return result

    module.DeepseekV4RDNAAttention.forward_mqa = forward
    module._hip_sparse_attn_decode = native
