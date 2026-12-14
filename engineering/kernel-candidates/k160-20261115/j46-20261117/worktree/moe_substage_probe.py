"""Capture existing layer-zero MoE boundaries without changing their values."""
import functools
import json
import os
from pathlib import Path

import torch

_bytes=0


def capture(stage,value,force=False,layer=None):
    global _bytes
    import moe_native_probe
    import physical_kv_hook
    batch=physical_kv_hook._batch_context
    active=moe_native_probe.context
    directory=os.environ.get('DSV4_MOE_SUBSTAGE_DIR')
    if not directory or batch is None or (not force and (active is None or active['batch_sequence']!=batch['batch_sequence'])):
        return
    if layer is None:
        layer=int(active.get('layer',0)) if active is not None else 0
    if isinstance(value,tuple):
        value=value[0]
    wanted=set(batch['control'].get('stage_positions',[]))
    indices=[i for i,p in enumerate(batch['positions'].tolist()) if p in wanted and i<value.shape[0]]
    if not indices:
        return
    target=Path(directory)
    packet=dict(layer=layer,stage=stage,batch_sequence=batch['batch_sequence'],phase=batch['control']['phase'],
        source_shape=list(value.shape),selected_rows=indices,positions=batch['positions'],
        input_ids=batch['input_ids'],request_ids=batch['request_ids'],histories=batch['histories'],
        query_boundaries=batch['boundaries'],input_prefix_sha256=batch['input_prefix_sha256'],
        rank=torch.distributed.get_rank() if torch.distributed.is_initialized() else 0)
    rank=packet['rank']
    suffix='' if rank==0 else '-r'+str(rank)
    path=target/('stage-L%d-%s-b%d%s.pt'%(layer,stage,batch['batch_sequence'],suffix))
    # Deferred GPU clone + event, flushed after the forward: a mid-forward device
    # sync would perturb the diagnostic we are trying to observe.
    import target_stage_hook
    target_stage_hook.defer_packet(path,packet,value,64*1024**2)


def capture_native(args):
    import moe_native_probe
    active=moe_native_probe.context
    if active is None:
        return
    index=active.setdefault('gemm_calls',0)
    active['gemm_calls']+=1
    if index>1:
        # Only the two MoE GEMMs (gate_up, down) are token-major over the batch.
        return
    which='gate_up' if index==0 else 'down'
    tokens=len(active['positions'])
    for name,tensor in (('quantized',args[0]),('scales',args[1]),('accum',args[2])):
        if not isinstance(tensor,torch.Tensor) or tensor.ndim<2 or tensor.shape[0]!=tokens:
            continue
        capture(which+'_'+name,tensor.reshape(tokens,-1,tensor.shape[-1]))


def install(module):
    name=module.__name__
    if name.endswith('.parallel_state'):
        cls=module.GroupCoordinator
        original=cls.all_reduce
        seen=set()
        @functools.wraps(original)
        def reduce(self,value):
            import moe_native_probe
            active=moe_native_probe.context
            if active is None:
                return original(self,value)
            number=active.setdefault('collective_calls',0)
            active['collective_calls']+=1
            capture('collective%d_input'%number,value)
            result=original(self,value)
            capture('collective%d_output'%number,result)
            rank=torch.distributed.get_rank()
            if rank not in seen and self.world_size==4 and os.environ.get('DSV4_MOE_COLLECTIVE_REPRO')=='1':
                seen.add(rank)
                records=[]
                for rows in (1,4,13):
                    source=torch.full((rows,4096),(256.,1.,-256.,1.)[rank],
                        dtype=torch.bfloat16,device=value.device)
                    reduced=original(self,source).detach().cpu()
                    records.append(dict(rows=rows,unique=reduced.float().unique().tolist(),
                        equal_rows=all(torch.equal(reduced[0],r) for r in reduced),
                        exact_sum=2.,scope='Constant repeated rows per rank; same mathematical sum for every output element'))
                path=Path(os.environ['DSV4_MOE_SUBSTAGE_DIR'])/('collective-reproducer-r%d.json'%rank)
                path.parent.mkdir(parents=True,exist_ok=True)
                if not path.exists():
                    with path.open('x') as stream:
                        json.dump(records,stream,indent=2)
            return result
        cls.all_reduce=reduce
    elif name.endswith('.gate_linear'):
        cls=module.GateLinear
        original=cls.forward
        @functools.wraps(original)
        def forward(self,x):
            capture('router_input',x)
            result=original(self,x)
            capture('router_output',result)
            return result
        cls.forward=forward
    elif name.endswith('.rdna2_mxfp4_moe'):
        cls=module.RDNA2Mxfp4MoEExperts
        original=cls._apply_bf16_fast
        @functools.wraps(original)
        def apply(self,output,hidden,w1,w2,weights,ids,*args,**kwargs):
            capture('routed_input',hidden)
            capture('route_weights',weights)
            capture('route_ids',ids)
            result=original(self,output,hidden,w1,w2,weights,ids,*args,**kwargs)
            capture('routed_output',output)
            return result
        cls._apply_bf16_fast=apply
    elif name.endswith('.amd.model'):
        cls=module.DeepseekV4MLP
        original=cls.forward
        @functools.wraps(original)
        def shared(self,x):
            capture('shared_input',x)
            result=original(self,x)
            capture('shared_output',result)
            return result
        cls.forward=shared
