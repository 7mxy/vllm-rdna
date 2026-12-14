"""Read-only, bounded first-generating-stage capture for eager diagnostics."""
import functools
import os
from pathlib import Path
import time

import torch

_written = 0
_pending=[]
_pending_bytes=0


def stage_budget(control):
    budget=control.get('stage_byte_cap',16*1024**2)
    if not isinstance(budget,int) or isinstance(budget,bool) or not 0<budget<=64*1024**2:
        raise ValueError('Stage capture budget must be positive and at most64MiB')
    return budget


def defer_packet(path,packet,value,budget):
    global _pending_bytes
    indices=packet['selected_rows']
    if not indices or indices!=sorted(set(indices)) or indices[0]<0 or indices[-1]>=value.shape[0]:
        raise ValueError('Deferred snapshot requires unique ordered valid rows')
    reservation=len(indices)*(value.numel()//value.shape[0])*value.element_size()+4096
    if _written+_pending_bytes+reservation>budget:
        raise RuntimeError('Deferred stage capture reservation cap reached')
    if path.exists() or any(item[0]==path for item in _pending):
        raise FileExistsError(path)
    ranges=[]
    for row in indices:
        if ranges and row==ranges[-1][1]:
            ranges[-1]=(ranges[-1][0],row+1)
        else:
            ranges.append((row,row+1))
    parts=[value[start:end].detach() for start,end in ranges]
    snapshot=parts[0].clone() if len(parts)==1 else torch.cat(parts,dim=0)
    ready=None
    stream_id=None
    if value.is_cuda:
        stream=torch.cuda.current_stream(value.device)
        ready=torch.cuda.Event(enable_timing=False)
        ready.record(stream)
        stream_id=int(stream.cuda_stream)
    packet=dict(packet,values=snapshot,capture_mode='deferred_gpu_clone',capture_stream_id=stream_id)
    _pending.append((path,packet,ready,reservation,budget))
    _pending_bytes+=reservation


def flush_pending():
    """Wait only after the prior forward, preserving its latched provenance."""
    global _written,_pending_bytes
    while _pending:
        path,packet,ready,reservation,budget=_pending[0]
        if ready is not None:
            ready.synchronize()
        packet=dict(packet,values=packet['values'].cpu().clone(),
                    flushed_ns=time.monotonic_ns())
        path.parent.mkdir(exist_ok=True)
        with path.open('xb') as stream:
            torch.save(packet,stream)
        _written+=path.stat().st_size
        _pending.pop(0)
        _pending_bytes-=reservation
        if _written>budget:
            raise RuntimeError('Deferred stage capture file cap reached')


def install(module):
    original = module.DeepseekV4DecoderLayer._dump_debug_stage

    @functools.wraps(original)
    def dump(self, stage, value):
        global _written
        result = original(self, stage, value)
        directory = os.environ.get('DSV4_STAGE_DIR')
        if not directory or torch.compiler.is_compiling() or torch.cuda.is_current_stream_capturing():
            return result
        import physical_kv_hook
        batch = physical_kv_hook._batch_context
        if batch is None:
            return result
        control = batch['control']
        if os.environ.get('DSV4_MOE_PROBE_DIR') or os.environ.get('DSV4_MOE_SUBSTAGE_DIR'):
            import moe_native_probe
            probe_layer=int(control.get('moe_probe_layer',0))
            if self.layer_idx==probe_layer and stage=='ffn_in':
                moe_native_probe.context=dict(layer=probe_layer,batch_sequence=batch['batch_sequence'],
                    phase=control['phase'],positions=batch['positions'].tolist(),
                    input_ids=batch['input_ids'].tolist(),input_prefix_sha256=batch['input_prefix_sha256'])
            elif stage=='ffn_out':
                moe_native_probe.context=None
        if torch.distributed.get_rank()!=0:
            return result
        if self.layer_idx not in control.get('stage_layers', []):
            return result
        names=control.get('stage_names_by_layer',{}).get(str(self.layer_idx),control.get('stage_names'))
        if names is not None and stage not in names:
            return result
        wanted = set(control.get('stage_positions', []))
        indices = [i for i,p in enumerate(batch['positions'].tolist())
                   if p in wanted and i < value.shape[0]]
        if not indices:
            return result
        if _written >= stage_budget(control):
            raise RuntimeError('First-divergence stage capture cap reached')
        target = Path(directory)
        path = target / ('stage-L%d-%s-b%d.pt' % (self.layer_idx,stage,batch['batch_sequence']))
        packet = dict(layer=self.layer_idx,stage=stage,batch_sequence=batch['batch_sequence'],
            phase=control['phase'],prepared_ns=batch['prepared_ns'],captured_ns=time.monotonic_ns(),
            source_shape=list(value.shape),selected_rows=indices,
            positions=batch['positions'],input_ids=batch['input_ids'],
            request_ids=batch['request_ids'],histories=batch['histories'],
            query_boundaries=batch['boundaries'],input_prefix_sha256=batch['input_prefix_sha256'],
            scope='Eager target-only diagnostic; no graph, math, cache or sampling changes at stage hook')
        if control.get('stage_deferred') is True:
            defer_packet(path,packet,value,stage_budget(control))
            return result
        target.mkdir(exist_ok=True)
        packet['values']=value[indices].detach().cpu().clone()
        with path.open('xb') as stream:
            torch.save(packet,stream)
        _written += path.stat().st_size
        return result

    module.DeepseekV4DecoderLayer._dump_debug_stage = dump


def install_attention(module):
    """Capture internal attention stages (mqa_out, wo_a_out, wo_b_out, ...).

    The attention class keeps its own ``_dump_debug_stage`` and layer index
    (``_debug_layer_idx``), so it needs its own wrapper. Uses the same deferred
    machinery as the decoder-layer capture and skips duplicates rather than
    raising, so it cannot abort a forward.
    """
    original = module.DeepseekV4RDNAAttention._dump_debug_stage

    @functools.wraps(original)
    def dump(self, stage, value):
        global _written
        result = original(self, stage, value)
        directory = os.environ.get('DSV4_STAGE_DIR')
        if not directory or torch.compiler.is_compiling() or torch.cuda.is_current_stream_capturing():
            return result
        import physical_kv_hook
        batch = physical_kv_hook._batch_context
        if batch is None:
            return result
        layer = getattr(self, '_debug_layer_idx', None)
        if layer is None or not isinstance(value, torch.Tensor) or value.dim() == 0:
            return result
        control = batch['control']
        if layer not in control.get('stage_layers', []):
            return result
        names = control.get('stage_names_by_layer', {}).get(str(layer), control.get('stage_names'))
        if names is not None and stage not in names:
            return result
        wanted = set(control.get('stage_positions', []))
        indices = [i for i, p in enumerate(batch['positions'].tolist())
                   if p in wanted and i < value.shape[0]]
        if not indices or _written >= stage_budget(control):
            return result
        rank = torch.distributed.get_rank()
        target = Path(directory)
        path = target / ('stage-L%d-%s-r%d-b%d.pt' % (layer, stage, rank, batch['batch_sequence']))
        packet = dict(layer=layer, stage=stage, rank=rank, batch_sequence=batch['batch_sequence'],
            phase=control['phase'], prepared_ns=batch['prepared_ns'], captured_ns=time.monotonic_ns(),
            source_shape=list(value.shape), selected_rows=indices,
            positions=batch['positions'], input_ids=batch['input_ids'],
            request_ids=batch['request_ids'], histories=batch['histories'],
            query_boundaries=batch['boundaries'], input_prefix_sha256=batch['input_prefix_sha256'],
            scope='Eager attention-internal stage capture; no math, cache or sampling changes')
        try:
            if control.get('stage_deferred') is True:
                defer_packet(path, packet, value, stage_budget(control))
                return result
            target.mkdir(exist_ok=True)
            packet['values'] = value[indices].detach().cpu().clone()
            with path.open('xb') as stream:
                torch.save(packet, stream)
            _written += path.stat().st_size
        except FileExistsError:
            return result
        return result

    module.DeepseekV4RDNAAttention._dump_debug_stage = dump

    rank_original = module.DeepseekV4RDNAAttention._dump_debug_rank_stage

    @functools.wraps(rank_original)
    def rank_dump(self, stage, value):
        global _written
        result = rank_original(self, stage, value)
        directory = os.environ.get('DSV4_STAGE_DIR')
        if not directory or torch.compiler.is_compiling() or torch.cuda.is_current_stream_capturing():
            return result
        import physical_kv_hook
        batch = physical_kv_hook._batch_context
        if batch is None:
            return result
        layer = getattr(self, '_debug_layer_idx', None)
        if layer is None or not isinstance(value, torch.Tensor) or value.dim() == 0:
            return result
        control = batch['control']
        if layer not in control.get('stage_layers', []):
            return result
        names = control.get('stage_names_by_layer', {}).get(str(layer), control.get('stage_names'))
        if names is not None and stage not in names:
            return result
        wanted = set(control.get('stage_positions', []))
        indices = [i for i, p in enumerate(batch['positions'].tolist())
                   if p in wanted and i < value.shape[0]]
        if not indices or _written >= stage_budget(control):
            return result
        rank = torch.distributed.get_rank()
        target = Path(directory)
        path = target / ('stage-L%d-%s-r%d-b%d.pt' % (layer, stage, rank, batch['batch_sequence']))
        packet = dict(layer=layer, stage=stage, rank=rank, batch_sequence=batch['batch_sequence'],
            phase=control['phase'], prepared_ns=batch['prepared_ns'], captured_ns=time.monotonic_ns(),
            source_shape=list(value.shape), selected_rows=indices,
            positions=batch['positions'], input_ids=batch['input_ids'],
            request_ids=batch['request_ids'], histories=batch['histories'],
            query_boundaries=batch['boundaries'], input_prefix_sha256=batch['input_prefix_sha256'],
            scope='Eager rank-local attention stage capture; no math, cache or sampling changes')
        try:
            if control.get('stage_deferred') is True:
                defer_packet(path, packet, value, stage_budget(control))
                return result
            target.mkdir(exist_ok=True)
            packet['values'] = value[indices].detach().cpu().clone()
            with path.open('xb') as stream:
                torch.save(packet, stream)
            _written += path.stat().st_size
        except FileExistsError:
            return result
        return result

    module.DeepseekV4RDNAAttention._dump_debug_rank_stage = rank_dump
