"""CPU conformance to AngelSpec's uncompressed sparse index/correction path."""

import unittest
from types import SimpleNamespace

import torch
from torch import nn

from angelspec.models.dflash import _create_dflash_sparse_kv_indices
from angelspec.models.draft.dsv41_attentive_correction import DSV41AttentiveCorrection

from draft_core import DFly2Core, compact_layer
from fork_model import DraftMoE, shared_target_interfaces


class TinyBackbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = (None,)
        self.embed_tokens = nn.Embedding(17, 8)
        self.attn = DSV41AttentiveCorrection(SimpleNamespace(
            hidden_size=8, num_attention_heads=2, head_dim=4, qk_rope_head_dim=2,
            q_lora_rank=4, o_groups=1, o_lora_rank=4, rms_norm_eps=1e-6, rope_theta=160000,
            attentive_correction_block_keys=True, attentive_correction_block_mode="gated",
            attentive_correction_block_kv_in="hidden_embed", attentive_correction_backend="torch",
        ))
        with torch.no_grad():
            self.attn.wo_b.weight.normal_()
            self.attn.block_gate.weight.normal_()

    def mtp_fusion(self, noise, hidden, width):
        return torch.cat(((noise + hidden).unsqueeze(2), noise.new_zeros((noise.shape[0], 1, width - 1, 8))), dim=2)

    def forward(self, *, noise_embedding, draft_position_ids, **kwargs):
        return noise_embedding + draft_position_ids[..., None] / 20

    def hidden_correction(self, hidden, embeds, *, context):
        residual, _ = self.attn(hidden, embeds, **context)
        return hidden + residual


class DraftCoreTest(unittest.TestCase):
    def test_shared_sharded_head_and_packed_moe_contract(self):
        class Native(nn.Module):
            gate = SimpleNamespace(bias_vl=object())

            def forward(self, x, input_ids):
                self.got = (x.shape, input_ids.tolist())
                return x * 2

        native = Native()
        x = torch.arange(24).reshape(2, 3, 4)
        torch.testing.assert_close(DraftMoE(native)(x), x * 2)
        self.assertEqual(native.got, ((6, 4), [0] * 6))

        embedding, head = nn.Embedding(9, 4), object()

        def pick(lm_head, h):
            self.assertIs(lm_head, head)
            return (h.argmax(-1) + 4).long()

        model = SimpleNamespace(model=SimpleNamespace(embed_tokens=embedding), lm_head=head,
                                logits_processor=SimpleNamespace(get_top_tokens=pick))
        aliased, winner = shared_target_interfaces(SimpleNamespace(get_language_model=lambda: model))
        self.assertIs(aliased, embedding)
        self.assertEqual(winner(x[:, 0]).tolist(), [7, 7])

    def test_compact_keys_and_greedy_chain_match_angelspec(self):
        torch.manual_seed(41)
        anchor = torch.tensor([3, 1, -1])
        active = anchor >= 0
        picks = torch.tensor([[2, 0, -1], [0, 1, -1], [-1, -1, -1]])
        seq_len, width = 5, 12
        full = torch.randn(3, 2 * seq_len, 4)
        swa = anchor[:, None] + torch.arange(-2, 0)
        global_ok = active[:, None] & (picks >= 0) & (picks < anchor[:, None])
        swa_ok = active[:, None] & (swa >= 0)
        rows = torch.arange(3)[:, None]
        layer = compact_layer(full[rows, picks.clamp_min(0) + seq_len], global_ok,
                              full[rows, swa.clamp_min(0)], swa_ok, active, alignment=4)
        ref_keys = _create_dflash_sparse_kv_indices(
            anchor[:, None], active[:, None], seq_len, 6, picks[:, None], width,
            context_local_window=2, two_segment=True,
        )
        mapping = torch.cat((picks + seq_len, swa,
                             (2 * seq_len + torch.arange(6)).expand(3, -1)), dim=1)
        translated = mapping[:, None].expand(-1, 6, -1).gather(2, layer.keys.long().clamp_min(0))
        torch.testing.assert_close(translated.masked_fill(layer.keys < 0, -1), ref_keys.long())

        model = TinyBackbone().eval()
        head = nn.Linear(8, 17, bias=False).eval()
        core = DFly2Core(model, head, mask_token_id=16)
        bonus = torch.tensor([3, 7, -1])
        prev_hidden = torch.randn(3, 8)
        # Independently build the full-context reference and unroll the real
        # AngelSpec gated correction. Compare both the sparse layout and ids.
        ids = torch.full((2, 6), 16)
        ids[:, 0] = bonus[:2]
        noise = model.embed_tokens(ids)
        noise[:, 0] += noise[:, 0] + prev_hidden[:2]
        pos = anchor[:2, None] + torch.arange(6)
        hidden = noise + pos[..., None] / 20
        ref_context = {"latent": full[:2], "position_ids": pos, "block_size": 6,
                       "indices": ref_keys[:2].masked_fill(ref_keys[:2] >= 2 * seq_len, -1)}
        prev = torch.full_like(ids, 16)
        prev[:, :2] = bonus[:2, None]
        expected = []
        for slot in range(1, 6):
            corrected = model.hidden_correction(hidden, model.embed_tokens(prev), context=ref_context)
            token = head(corrected[:, slot]).argmax(-1)
            expected.append(token)
            if slot < 5:
                prev[:, slot + 1] = token
        actual = core(bonus, anchor, active, prev_hidden, [layer])
        torch.testing.assert_close(actual[:2], torch.stack(expected, dim=1))
        self.assertEqual(actual[2].tolist(), [-1] * 5)
        torch.testing.assert_close(core(bonus, anchor, active, prev_hidden, [layer], depth=3), actual[:, :3])
        direct = DFly2Core(model, pick_tokens=lambda row: head(row).argmax(-1), mask_token_id=16)
        torch.testing.assert_close(direct(bonus, anchor, active, prev_hidden, [layer]), actual)
