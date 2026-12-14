"""Research-only, default-OFF rank-order MoE/attention TP reduction.

Preserves rank operands, existing BF16/FP32 precision and model boundaries. Only
the transport/reduction order becomes independent of RCCL chunk ownership.
Eager-only until graph-scoped execution has separate validation.
"""
import functools
import os

import torch

_active = 0
_scope=[]
_attention_repro=False


def ordered_sum(gathered,rows,world_size):
    if gathered.shape[0]!=rows*world_size or world_size<1:
        raise ValueError('Invalid gathered rank-major shape')
    if gathered.dtype not in (torch.bfloat16,torch.float32):
        raise ValueError('Canonical reduction preserves BF16/FP32 only')
    result=gathered[:rows].clone()
    for rank in range(1,world_size):
        result.add_(gathered[rank*rows:(rank+1)*rows])
    return result


def enabled():
    if not any(os.environ.get(key)=='1' for key in ('DSV4_CANONICAL_MOE_TP_REDUCE','DSV4_CANONICAL_ATTN_TP_REDUCE')):
        return False
    if os.environ.get('EAGER')!='1':
        raise RuntimeError('Canonical MoE research flag is eager-only, not graph-qualified')
    return True


def install_group(module):
    if not enabled():
        return
    original=module.GroupCoordinator.all_reduce
    def canonical(self,value):
        output=torch.empty_like(value)
        for start in range(0,value.shape[0],512):
            chunk=value[start:start+512].contiguous()
            encoded=torch.zeros((self.world_size*len(chunk),)+chunk.shape[1:],dtype=torch.int32,device=chunk.device)
            rank=self.rank_in_group
            bits=chunk.view(torch.int16).to(torch.int32) if chunk.dtype==torch.bfloat16 else chunk.view(torch.int32)
            encoded[rank*len(chunk):(rank+1)*len(chunk)].copy_(bits)
            raw=original(self,encoded)
            gathered=raw.to(torch.int16).view(torch.bfloat16) if chunk.dtype==torch.bfloat16 else raw.view(torch.float32)
            output[start:start+len(chunk)].copy_(ordered_sum(gathered,len(chunk),self.world_size))
        return output
    @functools.wraps(original)
    def reduce(self,value):
        global _attention_repro
        if not _active or value.dtype not in (torch.bfloat16,torch.float32) or self.world_size!=4:
            return original(self,value)
        attention=bool(_scope and _scope[-1]==('attention',2) and os.environ.get('DSV4_ATTN_COLLECTIVE_PROBE'))
        if attention:
            import physical_kv_hook
            attention = physical_kv_hook._batch_context is not None
        if attention:
            from moe_substage_probe import capture
            capture('attn_collective_input',value,force=True,layer=2)
            legacy=original(self,value)
            capture('attn_collective_legacy',legacy,force=True,layer=2)
        output=canonical(self,value)
        if attention:
            capture('attn_collective_fixed',output,force=True,layer=2)
            if not _attention_repro:
                _attention_repro=True
                import json
                from pathlib import Path
                rank=torch.distributed.get_rank()
                source=torch.full((4,4096),(16777216.,1.,-16777216.,1.)[rank],dtype=torch.float32,device=value.device)
                legacy=original(self,source).cpu()
                fixed=canonical(self,source).cpu()
                with (Path(os.environ['DSV4_MOE_SUBSTAGE_DIR'])/('attention-reproducer-r%d.json'%rank)).open('x') as stream:
                    json.dump(dict(legacy_unique=legacy.unique().tolist(),fixed_unique=fixed.unique().tolist(),
                        fixed_equal_rows=all(torch.equal(fixed[0],r) for r in fixed),dtype='FP32',exact_sum=2.,fixed_order_reference=1.),stream,indent=2)
        return output
    module.GroupCoordinator.all_reduce=reduce


def install_model(module):
    if not enabled() or os.environ.get('DSV4_CANONICAL_MOE_TP_REDUCE')!='1':
        return
    original=module.DeepseekV4MoE.forward
    @functools.wraps(original)
    def forward(*args,**kwargs):
        global _active
        if torch.compiler.is_compiling() or torch.cuda.is_current_stream_capturing():
            raise RuntimeError('Canonical MoE scope must execute eagerly')
        _active+=1
        _scope.append(('moe',None))
        try:
            return original(*args,**kwargs)
        finally:
            _scope.pop()
            _active-=1
    module.DeepseekV4MoE.forward=forward


def install_attention(module):
    if not enabled() or os.environ.get('DSV4_CANONICAL_ATTN_TP_REDUCE')!='1':
        return
    original=module.DeepseekV4RDNAAttention._o_proj
    @functools.wraps(original)
    def projection(self,*args,**kwargs):
        global _active
        if torch.compiler.is_compiling() or torch.cuda.is_current_stream_capturing():
            raise RuntimeError('Canonical attention scope must execute eagerly')
        layer=int(self.prefix.split('.layers.',1)[1].split('.',1)[0])
        _active+=1
        _scope.append(('attention',layer))
        try:
            return original(self,*args,**kwargs)
        finally:
            _scope.pop()
            _active-=1
    module.DeepseekV4RDNAAttention._o_proj=projection
