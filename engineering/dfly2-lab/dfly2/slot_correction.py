"""Per-slot greedy evaluation of the DFly2-B6 gated correction head."""

import torch
from torch.nn import functional as F

from angelspec.models.draft.dsv41_mla import apply_rope, grouped_output, listed_latent_attention, rope_cos_sin


def _identity(x):
    return x


class GatedSlotCorrection:
    """State for a single proposal; request positions never outlive this forward."""

    def __init__(self, correction, hidden, anchor_embedding, context):
        self.correction = correction
        self.attn = attn = correction.attention
        if not (attn.block_gated and attn.block_kv_in_embed and context['block_size'] == hidden.shape[1]):
            raise ValueError("slot correction requires the DFly2 gated hidden-embedding block")
        self.hidden = hidden
        self.hnorm = correction.hidden_norm(hidden)
        self.latent = context['latent']
        self.indices = context['indices']
        self.cos, self.sin = rope_cos_sin(context['position_ids'], attn.rope_dim, attn.rope_theta, **attn.rope_yarn)
        self.block = hidden.new_zeros((*hidden.shape[:2], attn.head_dim), dtype=torch.float32)
        self.anchor_embed = correction.embed_norm(anchor_embedding.to(hidden.dtype))
        # Both slot 0 and slot 1 condition on the anchor, with different hidden
        # states and rotary positions. The causal block includes both keys.
        anchor_inputs = torch.cat([self.hnorm[:, :1], self.anchor_embed], dim=-1)
        self._store_key(0, anchor_inputs)
        self.distances = torch.arange(hidden.shape[1], device=hidden.device)

    def _store_key(self, slot, inputs):
        key = self.attn.kv_norm(self.attn.kv_in(inputs))
        key = apply_rope(key, self.cos[:, slot:slot+1], self.sin[:, slot:slot+1])
        self.block[:, slot:slot+1] = key

    def step(self, slot, embedding):
        idx = slice(slot, slot+1)
        c, a = self.correction, self.attn
        embed = self.anchor_embed if slot == 1 else c.embed_norm(embedding.to(self.hidden.dtype))
        inputs = torch.cat([self.hnorm[:, idx], embed], dim=-1)
        ff = F.silu(c.gate_proj(inputs)) * c.up_proj(inputs)
        tp = hasattr(c, 'tp_gather')
        if not tp:
            delta = c.down_proj(ff)
        cos, sin = self.cos[:, idx], self.sin[:, idx]
        q = a.wq_b(a.q_norm(a.q_in(inputs))).unflatten(-1, (a.num_heads, a.head_dim))
        q = apply_rope(q, cos.unsqueeze(2), sin.unsqueeze(2))
        indices = self.indices[:, idx]
        if tp:
            from draft_tp import compact_read, joint_gather
            if slot == 1:
                self.keys_fp32 = F.pad(self.latent.to(q.dtype).float(),
                                       (0, 0, 0, indices.size(-1) - self.latent.size(1)))
            read = compact_read(q, self.keys_fp32, indices, a.scaling, a.attn_sink)
        else:
            read = listed_latent_attention(q, self.latent.to(q.dtype), indices, backend=a.backend,
                                           scaling=a.scaling, sink=a.attn_sink,
                                           kernel=a.dsa_kernel if q.is_cuda else None)

        self._store_key(slot, inputs)
        back = slot - self.distances
        bias = a.block_rel_bias.float()[:, back.clamp_min(0)]
        logits = torch.bmm(q[:, 0].float(), self.block.transpose(1, 2)) * a.scaling + bias
        logits = logits.masked_fill(back < 0, torch.finfo(logits.dtype).min)
        norm = torch.logaddexp(torch.logsumexp(logits, dim=-1, keepdim=True),
                               a.block_sink.float().reshape(1, -1, 1))
        block_read = torch.bmm(torch.exp(logits - norm), self.block)
        gate = torch.tanh(a.block_gate(inputs).float() + a.block_gate_bias.float()[:, slot])
        read = torch.where((indices >= 0).any(-1)[..., None, None], read.float(), 0.0)
        read = read + block_read[:, None] * gate.unsqueeze(-1)
        out = grouped_output(read.to(q.dtype), cos, sin, a.wo_a, _identity if tp else a.wo_b, a.n_groups)
        if tp:
            ff, out = joint_gather(ff, out, c.tp_gather, c.tp_world)
            delta = c.down_proj(ff)
            out = a.wo_b(out)
        return (self.hidden[:, idx] + (delta.to(self.hidden.dtype) + out.to(delta.dtype)))[:, 0].contiguous()
