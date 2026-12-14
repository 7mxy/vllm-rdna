"""Opt-in drafter profiling preparation; never enabled by correctness arms.

This module is deliberately not wired into the validated reference yet.
Ranges label existing calls and do not replace arithmetic or allocate GPU
workspaces. The eventual profile arm must bound trace duration and disk size.
"""

from collections import defaultdict
import json
from pathlib import Path

import torch


def role(name):
    if name.endswith('.shared_experts'):
        return 'shared_experts'
    if name.endswith('.experts'):
        return 'routed_experts'
    if name.endswith('.mlp.impl'):
        return 'moe_total_including_routing_and_tp'
    if name.endswith('.self_attn'):
        return 'attention'
    if name == 'mtp_fusion':
        return 'mtp_fusion'
    if name == 'hidden_correction':
        return 'hidden_correction'
    return None


def install_ranges(model):
    """Explicitly called only by a future isolated profile arm."""
    handles, stacks = [], defaultdict(list)
    for name, module in model.named_modules():
        group = role(name)
        if group is None:
            continue
        label = f'dfly2::{group}::{name}'
        def before(_module, _inputs, name=name, label=label):
            scope = torch.profiler.record_function(label)
            scope.__enter__()
            stacks[name].append(scope)
        def after(_module, _inputs, _output, name=name):
            if stacks[name]:
                stacks[name].pop().__exit__(None, None, None)
        handles.append(module.register_forward_pre_hook(before))
        handles.append(module.register_forward_hook(after, always_call=True))
    return handles


def parameter_inventory(model, output):
    """Storage-deduplicated registered tensors; excludes shared target embeds.

    Custom/native allocations and nonregistered workspaces are not inferred.
    Use physical VRAM and allocator measurements alongside this receipt.
    """
    unique, records, totals = set(), [], defaultdict(int)
    for name, tensor in list(model.named_parameters()) + list(model.named_buffers()):
        if name.startswith('embed_tokens.'):
            continue
        storage = tensor.untyped_storage()
        key = (str(tensor.device), storage.data_ptr())
        size = storage.nbytes() if key not in unique else 0
        unique.add(key)
        group = ('routed_experts' if '.experts.' in name else
                 'shared_experts' if '.shared_experts.' in name else
                 'attention' if '.self_attn.' in name else
                 'hidden_correction' if name.startswith('hidden_correction.') else
                 'mtp_fusion' if name.startswith('mtp_fusion.') else 'other')
        totals[group] += size
        records.append(dict(name=name, shape=list(tensor.shape), dtype=str(tensor.dtype),
                            device=str(tensor.device), unique_storage_bytes=size))
    result = dict(unique_registered_bytes=sum(totals.values()), by_category=dict(totals),
        tensors=records, limitations=['Shared target embedding excluded. Nonregistered '
            'workspaces, native allocations and allocator reservation are not counted.'])
    with Path(output).open('x') as stream:
        json.dump(result, stream, indent=2)
    return result
