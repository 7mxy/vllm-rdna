"""Header-only conformance for the real DFly2 checkpoint; never loads payloads."""

import os
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from checkpoint import checkpoint_config, inspect_checkpoint, make_meta_model
from native_weights import NativeWeights


class NativeWeightRoutingTest(unittest.TestCase):
    def test_ep_ownership_packed_scales_and_shared_shards(self):
        class Layer:
            def named_parameters(self):
                return params.items()

        params, calls = {}, []

        def register(name):
            param = torch.nn.Parameter(torch.zeros(1))
            def loader(dst, tensor, *args, **kwargs):
                self.assertIs(dst, param)
                calls.append((name, tensor.dtype, tensor.tolist(), args, kwargs))
                return True
            param.weight_loader = loader
            params[name] = param

        for name in ("gate.weight", "gate.e_score_correction_bias", "shared_experts.gate_up_proj.weight",
                     "shared_experts.down_proj.weight", "w13_weight", "w13_weight_scale",
                     "w2_weight", "w2_weight_scale"):
            register(name)
        mapping = [("w13_", "experts.4.w1.", 4, "w1"), ("w2_", "experts.4.w2.", 4, "w2"),
                   ("w13_", "experts.4.w3.", 4, "w3")]
        native = NativeWeights([Layer()], [mapping], [(4,)])
        prefix = "model.layers.0.ffn."
        data = torch.tensor([-1], dtype=torch.int8)
        native(prefix + "experts.5.w1.weight", data)  # not owned by this rank
        native(prefix + "gate.bias_vl", data)  # language-only path has no vision bias
        self.assertFalse(calls)
        with self.assertRaisesRegex(ValueError, "missing"):
            native.verify()
        for _, key in sorted(native.expected):
            native(prefix + key, data)
        native.verify()
        scales = [c for c in calls if c[0].endswith("weight_scale")]
        self.assertEqual(len(scales), 3)
        self.assertTrue(all(c[1] == torch.uint8 and c[2] == [255] and c[4]["expert_id"] == 4 for c in scales))
        self.assertEqual([c[3] for c in calls if c[0] == "shared_experts.gate_up_proj.weight"], [(0,), (1,)])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            native(prefix + "experts.4.w1.weight", data)


@unittest.skipUnless(os.environ.get("DFLY2_TEST_WEIGHTS") and os.environ.get("DFLY2_TEST_CONFIG"),
                     "set DFLY2_TEST_WEIGHTS and DFLY2_TEST_CONFIG for the real checkpoint")
class CheckpointTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = Path(os.environ["DFLY2_TEST_WEIGHTS"])
        cls.model = make_meta_model(checkpoint_config(cls.root, os.environ["DFLY2_TEST_CONFIG"]))

    def test_real_checkpoint_maps_parameters_without_allocating(self):
        self.assertTrue(all(p.is_meta for p in self.model.parameters()))
        self.assertEqual(inspect_checkpoint(self.root, self.model),
                         {"shards": 4, "dense_tensors": 70, "native_moe_tensors": 2322})

    def test_missing_expert_scale_rejected_before_payload_access(self):
        import json
        actual = (self.root / "model.safetensors.index.json").read_text()
        data = json.loads(actual)
        del data["weight_map"]["model.layers.2.ffn.experts.127.w3.scale"]
        with patch.object(Path, "read_text", return_value=json.dumps(data)):
            with self.assertRaisesRegex(ValueError, "packed=1"):
                inspect_checkpoint(self.root, self.model)
