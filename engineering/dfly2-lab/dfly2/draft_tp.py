"""Inference-only TP over private DFly2 heads and correction channels.

Gather *before* the final projections: no cross-rank partial sums or new
rounding boundaries. Only compact_layer inputs (identity columns or -1).
"""
from types import MethodType

import torch
from torch import nn


def compact_read(q, kv, indices, scaling, sink):
    # compact_layer already puts every valid key in its indexed column.
    # Broadcast KV over slots, retaining the reference row GEMM geometry.
    # Folding slots into heads changed BF16 outputs on captured CPU inputs.
    b, s, h, d = q.shape
    width = indices.size(-1)
    keys = kv.float()
    if keys.size(1) != width:
        keys = nn.functional.pad(keys, (0, 0, 0, width - keys.size(1)))
    keys = keys[:, None]
    logits = torch.matmul(q.float(), keys.transpose(-1, -2)) * scaling
    logits.masked_fill_(indices[:, :, None] < 0, -torch.inf)
    sinks = sink.float().view(1, 1, h, 1).expand(b, s, h, 1)
    probs = torch.cat((logits, sinks), -1).softmax(-1)[..., :-1]
    return torch.matmul(probs, keys).to(q.dtype)


def _attend(self, q, latent, indices):
    return compact_read(q, latent, indices, self.scaling, self.attn_sink)


class GatherProjection(nn.Module):
    def __init__(self, projection, gather):
        super().__init__()
        self.projection = projection
        self.gather = gather

    def forward(self, x):
        return self.projection(self.gather(x.contiguous(), dim=-1))


def joint_gather(ff, attn, gather, world):
    # Rank-major [ff0, a0, ff1, a1, ...] -> two full input vectors.
    packed = gather(torch.cat((ff, attn), -1), dim=-1).unflatten(-1, (world, -1))
    return tuple(x.flatten(-2).contiguous() for x in packed.split((ff.size(-1), attn.size(-1)), -1))


@torch.no_grad()
def shard_private(model, rank, world, gather):
    if not 0 <= rank < world or hasattr(model.hidden_correction, 'tp_gather'):
        raise ValueError('invalid or repeated private TP setup')

    def shard(module, name):
        p = getattr(module, name)
        if p.size(0) % world:
            raise ValueError(f'unaligned {name}: {p.shape}')
        # contiguous() alone retains the entire checkpoint allocation.
        setattr(module, name, nn.Parameter(p.chunk(world, 0)[rank].clone(), requires_grad=False))

    def column(linear):
        if linear.bias is not None:
            raise ValueError('expected bias-free private projection')
        shard(linear, 'weight')
        linear.out_features //= world

    def heads(a, field):
        n = getattr(a, field)
        if a.n_groups % world or n % a.n_groups or a.wo_a.out_features % a.n_groups:
            raise ValueError('TP must own whole attention groups')
        column(a.wq_b)
        column(a.wo_a)
        shard(a, 'attn_sink')
        setattr(a, field, n // world)
        a.n_groups //= world

    for layer in model.layers:
        a = layer.self_attn
        heads(a, 'n_heads')
        a._attend_sparse = MethodType(_attend, a)
        a.wo_b = GatherProjection(a.wo_b, gather)

    c = model.hidden_correction
    a = c.attention
    heads(a, 'num_heads')
    for name in ('block_sink', 'block_rel_bias', 'block_gate_bias'):
        shard(a, name)
    column(a.block_gate)
    column(c.gate_proj)
    column(c.up_proj)
    c.tp_gather = gather
    c.tp_world = world
