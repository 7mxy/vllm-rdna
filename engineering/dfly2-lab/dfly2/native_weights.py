"""Route DFly2 checkpoint tensors through the fork's rank-local weight loaders."""

import re

import torch


_NAME = re.compile(r"model\.layers\.(\d+)\.ffn\.(.+)")
_EXPERT = re.compile(r"experts\.(\d+)\.(w[123])\.(weight|scale)")
_SHARED = {
    "shared_experts.w1.weight": ("shared_experts.gate_up_proj.weight", 0),
    "shared_experts.w2.weight": ("shared_experts.down_proj.weight", None),
    "shared_experts.w3.weight": ("shared_experts.gate_up_proj.weight", 1),
}


class NativeWeights:
    """Fail closed unless every expected per-rank shard is loaded exactly once."""

    def __init__(self, layers, mappings, owned):
        self.params = [dict(layer.named_parameters()) for layer in layers]
        self.experts = [{(src, eid): (dst, shard) for dst, src, eid, shard in m} for m in mappings]
        self.expected = set()
        for l, (params, ids) in enumerate(zip(self.params, owned, strict=True)):
            for e in ids:
                self.expected.update((l, f"experts.{e}.{w}.{k}")
                                     for w in ("w1", "w2", "w3") for k in ("scale", "weight"))
            self.expected.update((l, k) for k in (*_SHARED, "gate.weight", "gate.bias"))
            if "gate.bias_vl" in params:
                self.expected.add((l, "gate.bias_vl"))
        self.loaded = set()

    @torch.no_grad()
    def __call__(self, checkpoint_name, data):
        match = _NAME.fullmatch(checkpoint_name)
        if match is None:
            raise ValueError(f"not a native MoE tensor: {checkpoint_name}")
        layer, name = int(match[1]), match[2]
        params = self.params[layer]
        key = (layer, name)
        if key in self.loaded:
            raise ValueError(f"duplicate native MoE load: {checkpoint_name}")
        expert = _EXPERT.fullmatch(name)
        if expert:
            expert_id, proj, kind = int(expert[1]), expert[2], expert[3]
            if key not in self.expected:
                return  # Other EP ranks own this packed tensor.
            dst, shard = self.experts[layer][(f"experts.{expert_id}.{proj}.", expert_id)]
            if kind == "scale":
                # Preserve E8M0 bytes; numeric conversion corrupts the exponent.
                dst += "weight_scale"
                data = data.view(torch.uint8)
            else:
                dst += "weight"
            p = params[dst]
            if not p.weight_loader(p, data, dst, shard_id=shard, expert_id=expert_id,
                                   return_success=True):
                raise ValueError(f"fork rejected a rank-local packed tensor: {checkpoint_name}")
        elif name == "gate.bias_vl" and key not in self.expected:
            return  # Language-only worker has no image-token router parameter.
        elif name in _SHARED:
            dst, shard = _SHARED[name]
            p = params[dst]
            if shard is None:
                p.weight_loader(p, data)
            else:
                p.weight_loader(p, data, shard)
        elif name in ("gate.weight", "gate.bias", "gate.bias_vl"):
            p = params["gate.e_score_correction_bias" if name == "gate.bias" else name]
            loader = getattr(p, "weight_loader", None)
            if loader is None:
                if p.shape != data.shape:
                    raise ValueError(f"router shape mismatch: {checkpoint_name}")
                p.copy_(data)
            else:
                loader(p, data)
        else:
            raise ValueError(f"unrecognized native MoE tensor: {checkpoint_name}")
        self.loaded.add(key)

    def verify(self):
        if self.loaded != self.expected:
            raise ValueError(f"incomplete rank-local DFly2 weights: {len(self.expected - self.loaded)} missing")


def fork_native_weights(layers):
    """Bind existing ROCm modules; this intentionally does not create the MoE."""
    from vllm.model_executor.layers.fused_moe import fused_moe_make_expert_params_mapping

    mappings, owned = [], []
    for layer in layers:
        if layer.n_routed_experts != 128 or layer.n_activated_experts != 3:
            raise ValueError("DFly2 requires the 128-expert/top-3 draft MoE")
        mappings.append(fused_moe_make_expert_params_mapping(layer, "w1", "w2", "w3", 128))
        placement = layer.experts.expert_map
        indices = tuple(range(128)) if placement is None else tuple(
            i for i, local in enumerate(placement.to(device="cpu").tolist()[:128]) if local >= 0
        )
        owned.append(indices)
    return NativeWeights(layers, mappings, owned)
