"""Instantiate only the DFly2 draft model using the fork's ROCm MoE modules."""

from copy import copy
from functools import partial
import json
import os
from pathlib import Path

import torch
from torch import nn

from checkpoint import checkpoint_config, load_checkpoint, make_meta_model
from draft_core import DFly2Core
from native_weights import fork_native_weights


class DraftMoE(nn.Module):
    def __init__(self, native):
        super().__init__()
        self.native = native

    def forward(self, hidden_states):
        # The host MoE consumes packed [tokens, hidden], while AngelSpec's
        # decoder passes [requests, slots, hidden]. DFly2 is text-only here.
        packed = hidden_states.reshape(-1, hidden_states.shape[-1])
        if self.native.gate.bias_vl is None:
            result = self.native(packed)
        else:
            text_ids = torch.zeros(packed.shape[0], dtype=torch.int32, device=packed.device)
            result = self.native(packed, input_ids=text_ids)
        return result.reshape_as(hidden_states)


def shared_target_interfaces(target):
    target = target.get_language_model() if hasattr(target, "get_language_model") else target
    embedding = target.model.embed_tokens
    # Unlike compute_logits(), get_top_tokens() returns the winning global IDs
    # on every TP rank without gathering the full vocabulary logits.
    pick_tokens = partial(target.logits_processor.get_top_tokens, target.lm_head)
    if os.getenv('DFLY2_PROPOSAL_BUDGET') == '1':
        from proposal_budget import pick_with_probability
        from vllm.distributed import tensor_model_parallel_all_gather
        pick_tokens = partial(pick_with_probability, target.logits_processor, target.lm_head,
                              gather=tensor_model_parallel_all_gather)
    return embedding, pick_tokens


def build_fork_core(vllm_config, target, device, root, angel_config):
    """Worker-only loader. Must replace DSpark, not coexist with it."""
    from vllm.compilation.backends import set_model_tag
    from vllm.config import set_current_vllm_config
    from vllm.model_executor.model_loader.utils import process_weights_after_loading
    from vllm.models.deepseek_v41.amd.model import DeepseekV4MoE
    from vllm.models.deepseek_v41.quant_config import DeepseekV4FP8Config
    from vllm.platforms import current_platform
    from vllm.utils.torch_utils import set_default_torch_dtype

    p = vllm_config.parallel_config
    if (not current_platform.is_rocm() or device.type != "cuda"
            or p.tensor_parallel_size != 4 or not p.enable_expert_parallel
            or p.pipeline_parallel_size != 1 or p.data_parallel_size != 1
            or p.prefill_context_parallel_size != 1 or p.decode_context_parallel_size != 1
            or p.enable_eplb):
        raise ValueError("DFly2 bring-up expects ROCm TP4/EP without PP, DP, CP or EPLB")
    hf = vllm_config.model_config.hf_config
    if (hf.num_hidden_layers != 40 or hf.hidden_size != 5120 or hf.vocab_size != 129280
            or getattr(hf, "dspark_n_routed_experts", 0) != 128
            or getattr(hf, "dspark_num_experts_per_tok", 0) != 3
            or hf.moe_intermediate_size != 2304 or getattr(hf, "expert_dtype", "fp4") != "fp4"):
        raise ValueError("DFly2 bring-up expects the compatible DeepSeek V4.1 Flash checkpoint")
    config = checkpoint_config(root, angel_config)
    embedding, pick_tokens = shared_target_interfaces(target)
    release = json.loads((Path(root) / "config.json").read_text())
    # The release has BF16 shared experts and packed MXFP4 routed experts.
    # Do not inherit any target quantisation override for these private layers.
    draft_vllm_config = copy(vllm_config)
    draft_vllm_config.quant_config = DeepseekV4FP8Config.from_config(release["quantization_config"])
    # vLLM's own loader wraps model construction in set_default_torch_dtype;
    # this loader does not, so without it the unquantized shared experts and
    # router gate would materialize as fp32 and reject the bf16 draft
    # activations. Build and load every private tensor under the model dtype.
    dtype = draft_vllm_config.model_config.dtype
    with set_default_torch_dtype(dtype):
        model = make_meta_model(config)
        with set_model_tag("dfly2_head"), set_current_vllm_config(draft_vllm_config), torch.device(device):
            native = [DeepseekV4MoE(draft_vllm_config, prefix=f"model.layers.{40+i}.ffn") for i in range(3)]
            if any(layer.shared_experts is None or layer.use_mega_moe for layer in native):
                raise ValueError("DFly2 requires the unfused shared expert path")
            weights = fork_native_weights(native)
            if any(layer.n_local_experts != 32 for layer in native):
                raise ValueError("DFly2 requires exactly 32 routed experts per rank")
            load_checkpoint(root, model, embedding, [DraftMoE(layer) for layer in native], weights, device=device)
            # Process just the newly loaded MoEs, not the aliased target embedding.
            process_weights_after_loading(nn.ModuleList(native), draft_vllm_config.model_config, device)
    if os.environ.get('DFLY2_PRIVATE_TP') == '1':
        from draft_tp import shard_private
        from vllm.distributed import get_tp_group
        if os.environ.get('DFLY2_SLOT_CORRECTION') != '1':
            raise ValueError('private TP requires slot correction')
        group = get_tp_group()
        gather = group.all_gather
        if os.getenv('DFLY2_ITER_PROF') == '1':
            from iteration_prof import timed_gather
            gather = timed_gather(gather)
        shard_private(model, group.rank_in_group, group.world_size, gather)
    early_term = os.environ.get('DFLY2_EARLY_TERM_THRESHOLD')
    early_term_threshold = None
    if early_term:
        try:
            early_term_threshold = float(early_term)
        except ValueError as exc:
            raise ValueError('DFLY2_EARLY_TERM_THRESHOLD must be a float in (0, 1]') from exc
    return DFly2Core(model, pick_tokens=pick_tokens, mask_token_id=config.mask_token_id,
                     correction_source=config.attentive_correction_source_layer,
                     slot_correction=os.environ.get('DFLY2_SLOT_CORRECTION') == '1',
                     early_term_threshold=early_term_threshold).eval()
