"""Manifest validation and streamed loading for the DFly2-B6 lab checkpoint."""

import json
import re
from collections import defaultdict
from pathlib import Path

import torch
from safetensors import safe_open


_EXPERT = re.compile(r"model\.layers\.(\d+)\.ffn\.experts\.(\d+)\.(w[123])\.(weight|scale)")
_NATIVE_MOE = re.compile(r"model\.layers\.(\d+)\.ffn\.(gate|shared_experts)\.(.+)")
_EXPERT_DIMS = {"w1": (2304, 5120), "w2": (5120, 2304), "w3": (2304, 5120)}


def checkpoint_config(root, angel_config):
    from angelspec.models.draft.dfly2 import DFly2Config

    base = json.loads(Path(angel_config).read_text())
    release = json.loads((Path(root) / "config.json").read_text())["dfly_config"]
    ac = release["attentive_correction"]
    if (release["block_size"] != 6 or release["causal_block"]
            or release["target_kv_layers"] != [28, 32, 36]
            or release["mtp_fusion"] != "slot0" or base["mtp_fusion"] != "slot0"
            or ac["block_mode"] != "gated" or ac["block_kv_in"] != "hidden_embed"
            or not ac["block_keys"]):
        raise ValueError("checkpoint does not match the supported DFly2-B6 architecture")
    base.update(
        hidden_correction_intermediate_size=release["hidden_correction"]["intermediate_size"],
        attentive_correction=True, attentive_correction_source_layer=ac["source_layer"],
        attentive_correction_block_keys=ac["block_keys"],
        attentive_correction_block_mode=ac["block_mode"],
        attentive_correction_block_kv_in=ac["block_kv_in"],
        enable_confidence_head=False,
        dsa_backend="torch",
    )
    return DFly2Config(**base)


def make_meta_model(config):
    from angelspec.models.draft.dfly2 import DFly2DraftModel

    with torch.device("meta"):
        return DFly2DraftModel(config)


def _plan(root, model):
    """Check every tensor against the expected shape and its owning shard."""
    root = Path(root)
    index = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
    grouped = defaultdict(dict)
    dense = {n: p.shape for n, p in model.named_parameters()
             if n != "embed_tokens.weight" and not re.match(r"layers\.\d+\.mlp\.", n)}
    expected_packed = {(l, e, w, kind) for l in range(3) for e in range(128)
                       for w in _EXPERT_DIMS for kind in ("weight", "scale")}
    expected_moe = {(l, "gate", field): shape for l in range(3) for field, shape in
                    (("weight", (128, 5120)), ("bias", (128,)), ("bias_vl", (128,)))}
    expected_moe.update({(l, "shared_experts", f"{w}.weight"): shape
                         for l in range(3) for w, shape in _EXPERT_DIMS.items()})
    for name, shard in index.items():
        if not re.fullmatch(r"model-\d{5}-of-\d{5}\.safetensors", shard):
            raise ValueError(f"unexpected DFly2 shard name: {shard}")
        if (expert := _EXPERT.fullmatch(name)) is not None:
            l, e, w, kind = expert.groups()
            key = (int(l), int(e), w, kind)
            expected_packed.remove(key)
            out, inp = _EXPERT_DIMS[w]
            shape = (out, inp // (2 if kind == "weight" else 32))
            dtype = "I8" if kind == "weight" else "F8_E8M0"
            dst = None
        elif (moe := _NATIVE_MOE.fullmatch(name)) is not None:
            l, group, field = moe.groups()
            shape = expected_moe.pop((int(l), group, field))
            dtype = "F32" if group == "gate" and field.startswith("bias") else "BF16"
            dst = None
        else:
            if not name.startswith("model."):
                raise ValueError(f"unexpected DFly2 tensor: {name}")
            dst = (name.removeprefix("model.").replace(".attn_norm.", ".input_layernorm.")
                   .replace(".ffn_norm.", ".post_attention_layernorm.").replace(".attn.", ".self_attn."))
            shape = tuple(dense.pop(dst))
            dtype = ("BF16", "F32")
        grouped[shard][name] = (dst, shape, dtype)
    if dense or expected_packed or expected_moe:
        raise ValueError(f"incomplete DFly2 manifest: dense={len(dense)} packed={len(expected_packed)} moe={len(expected_moe)}")
    for shard, tensors in grouped.items():
        with safe_open(root / shard, framework="pt", device="cpu") as f:
            if set(f.keys()) != set(tensors):
                raise ValueError(f"weight index does not exactly describe {shard}")
            for name, (_, shape, dtype) in tensors.items():
                sl = f.get_slice(name)
                accepted = (dtype,) if isinstance(dtype, str) else dtype
                if tuple(sl.get_shape()) != shape or sl.get_dtype() not in accepted:
                    raise ValueError(f"{name}: expected {shape}/{dtype}, found {sl.get_shape()}/{sl.get_dtype()}")
    return grouped


def inspect_checkpoint(root, model):
    plan = _plan(root, model)
    groups = [item for shard in plan.values() for item in shard.values()]
    return {"shards": len(plan), "dense_tensors": sum(x[0] is not None for x in groups),
            "native_moe_tensors": sum(x[0] is None for x in groups)}


@torch.no_grad()
def load_checkpoint(root, model, embedding, moe_layers, copy_native, *, device):
    """Replace meta MoE/embedding and stream tensors into the final rank storage.

    `copy_native(name, tensor)` places a CPU checkpoint tensor using the
    rank-local fork loader. Its `verify()` checks per-rank coverage. Quant
    postprocessing belongs to the caller. No expansion of packed experts here.
    """
    plan = _plan(root, model)
    if len(moe_layers) != 3 or not all(p.is_meta for p in model.parameters()):
        raise ValueError("loader requires a meta model and three native MoE layers")
    model.embed_tokens = embedding
    for layer, moe in zip(model.layers, moe_layers, strict=True):
        layer.mlp = moe
    for shard, tensors in plan.items():
        with safe_open(Path(root) / shard, framework="pt", device="cpu") as f:
            for name, (dst, _, _) in tensors.items():
                tensor = f.get_tensor(name)
                if dst is None:
                    copy_native(name, tensor)
                else:
                    parent, _, attr = dst.rpartition(".")
                    module = model.get_submodule(parent) if parent else model
                    setattr(module, attr, torch.nn.Parameter(tensor.to(device=device), requires_grad=False))
    copy_native.verify()
    missing = [n for n, t in (*model.named_parameters(), *model.named_buffers()) if t.is_meta]
    if missing:
        raise ValueError(f"DFly2 tensors left on meta device: {missing}")
    return model.eval()
