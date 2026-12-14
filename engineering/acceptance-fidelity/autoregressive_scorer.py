#!/usr/bin/env python3
"""Autoregressive DFly2 scorer for fidelity comparison against teacher-forced.

Runs both teacher-forced and autoregressive modes on identical captured inputs,
comparing per-slot logits, top-k tokens, and accepted prefix lengths to identify
the earliest numerical divergence.

Usage:
  HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= CUDA_VISIBLE_DEVICES= PYTHONPATH=/opt/deepseek-v41/AngelSpec \
    /opt/deepseek-v41/dfly2-data/venv/bin/python autoregressive_scorer.py --dump DIR \
      --sample p00.safetensors --anchor-start 14 --anchor-stop 15 [--out JSON]
"""
import os
# CPU-only: never open a KFD/HIP context
for _v in ("HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES"):
    os.environ[_v] = ""

import argparse
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F


def _no_gpu(*a, **k):
    raise RuntimeError("autoregressive_scorer is CPU-only: GPU init blocked")


torch.cuda.is_available = lambda: False
torch.cuda.device_count = lambda: 0
torch.cuda._lazy_init = _no_gpu
torch._C._cuda_getDeviceCount = lambda: 0


def assert_no_kfd():
    with open("/proc/self/maps") as m:
        if any("kfd" in l for l in m):
            sys.stderr.write("FATAL: /dev/kfd mapped; aborting to free the GPU\n")
            os._exit(3)


from safetensors import safe_open

DRAFT = "/opt/deepseek-v41/dfly2-data/DS-V4.1-Flash-DFly2-B6"
TARGET = "/opt/deepseek-v41/model-storage/models/V41-IQ2XS-hybrid-local"
ANGEL_CFG = "/opt/deepseek-v41/AngelSpec/angelspec/config/dfly2_dsv41_flash_draft_config.json"
CAPTURE_LAYERS = (20, 28, 32, 36)
BLOCK = 6


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


class TargetNorm(nn.Module):
    def __init__(self, weight, eps):
        super().__init__()
        self.weight = nn.Parameter(weight, requires_grad=False)
        self.eps = eps

    def forward(self, x):
        xf = x.float()
        xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        return (xf * self.weight.float()).to(x.dtype)


def draft_config():
    from angelspec.models.draft.dfly2 import DFly2Config

    cfg = json.load(open(ANGEL_CFG))
    rel = json.load(open(os.path.join(DRAFT, "config.json")))["dfly_config"]
    ac = rel["attentive_correction"]
    assert rel["block_size"] == BLOCK and rel["target_kv_layers"] == [28, 32, 36]
    assert rel["mtp_fusion"] == cfg["mtp_fusion"] == "slot0"
    cfg.update(
        hidden_correction_intermediate_size=rel["hidden_correction"]["intermediate_size"],
        attentive_correction=True,
        attentive_correction_source_layer=ac["source_layer"],
        attentive_correction_block_keys=ac["block_keys"],
        attentive_correction_block_mode=ac["block_mode"],
        attentive_correction_block_kv_in=ac["block_kv_in"],
        enable_confidence_head=False,
        dsa_backend="torch",
    )
    return DFly2Config(**cfg)


def ckpt_to_param(key):
    """Released (serving) key -> DFly2DraftModel parameter name, or None for experts."""
    k = key[len("model."):]
    if ".ffn.experts." in k:
        return None
    rep = [
        (".attn_norm.weight", ".input_layernorm.weight"),
        (".ffn_norm.weight", ".post_attention_layernorm.weight"),
        (".attn.", ".self_attn."),
        (".ffn.gate.weight", ".mlp.router.gate.weight"),
        (".ffn.gate.bias", ".mlp.expert_bias"),
        (".ffn.shared_experts.w1.", ".mlp.shared_mlp.gate_proj."),
        (".ffn.shared_experts.w3.", ".mlp.shared_mlp.up_proj."),
        (".ffn.shared_experts.w2.", ".mlp.shared_mlp.down_proj."),
    ]
    if k.startswith("layers."):
        if k.endswith(".ffn.gate.bias_vl"):
            return "SKIP"
        for a, b in rep:
            k = k.replace(a, b)
    return k


def _patch_fused_experts():
    from angelspec.models.draft import mtp

    def forward(self, xs, offs):
        out = xs.new_empty(xs.shape[0], self.weight.shape[2], dtype=torch.float32)
        start = 0
        for e, end in enumerate(offs.tolist()):
            if end > start:
                out[start:end] = xs[start:end].float() @ self.weight[e].float()
            start = end
        return out.to(xs.dtype)

    mtp.FusedExpertProj.forward = forward


@torch.no_grad()
def build(dtype=torch.bfloat16):
    from angelspec.models.dflash import DFlashModel
    from angelspec.models.draft.dfly2 import DFly2DraftModel
    from angelspec.models.target.block_quant import dequant_fp4_packed
    from angelspec.models.target.dsv41_target import DSV41TargetReuse, dsv41_reuse_input_layers

    cfg = draft_config()
    tcfg = json.load(open(os.path.join(TARGET, "config.json")))
    log("reuse input layers for kv/index [28,32,36]:", dsv41_reuse_input_layers(tcfg, [28, 32, 36], [28, 32, 36]))
    torch.set_default_dtype(dtype)
    with torch.device("meta"):
        dm = DFly2DraftModel(cfg)
    dm = dm.to_empty(device="cpu")
    torch.set_default_dtype(torch.float32)
    params = dict(dm.named_parameters())
    params.update(dict(dm.named_buffers()))
    filled = set()
    idx = json.load(open(os.path.join(DRAFT, "model.safetensors.index.json")))["weight_map"]
    by_file = {}
    for k, f in idx.items():
        by_file.setdefault(f, []).append(k)
    unused = []
    for f, keys in sorted(by_file.items()):
        with safe_open(os.path.join(DRAFT, f), "pt") as h:
            for k in keys:
                name = ckpt_to_param(k)
                if name == "SKIP" or k.endswith(".scale"):
                    continue
                if name is None:  # routed expert
                    parts = k.split(".")
                    L, E, w = int(parts[2]), int(parts[5]), parts[6]
                    W = dequant_fp4_packed(h.get_tensor(k), h.get_tensor(k[: -len("weight")] + "scale"))
                    pn = {"w1": "experts_gate_proj", "w3": "experts_up_proj", "w2": "experts_down_proj"}[w]
                    pname = f"layers.{L}.mlp.{pn}.weight"
                    params[pname].data[E].copy_(W.t())
                    filled.add((pname, E))
                    continue
                if name not in params:
                    unused.append(k)
                    continue
                t = h.get_tensor(k)
                if tuple(t.shape) != tuple(params[name].shape):
                    raise ValueError(f"{k}->{name}: {tuple(t.shape)} vs {tuple(params[name].shape)}")
                params[name].data.copy_(t)
                filled.add(name)
    # shared with target
    with safe_open(os.path.join(TARGET, "kp-dense.safetensors"), "pt") as h:
        params["embed_tokens.weight"].data.copy_(h.get_tensor("embed.weight"))
        filled.add("embed_tokens.weight")
        lm_head = h.get_tensor("head.weight").to(dtype)
        tnorm = TargetNorm(h.get_tensor("norm.weight").float(), float(tcfg["text_config"]["rms_norm_eps"]))
    missing = []
    for n, p in dm.named_parameters():
        if n in filled:
            continue
        if any(s in n for s in ("experts_gate_proj", "experts_up_proj", "experts_down_proj")):
            got = sum(1 for x in filled if isinstance(x, tuple) and x[0] == n)
            if got != p.shape[0]:
                missing.append(f"{n} ({got}/{p.shape[0]} experts)")
            continue
        if n.startswith("confidence_head"):
            continue
        missing.append(n)
    log("unused ckpt keys:", unused[:20], len(unused))
    log("missing params:", missing)
    if missing:
        raise SystemExit("weights incomplete")
    # Zen2 CPU has no bf16 GEMM: compute in fp32.
    for n, p in dm.named_parameters():
        if not any(s in n for s in ("experts_gate_proj", "experts_up_proj", "experts_down_proj")):
            p.data = p.data.float()
    lm_head = lm_head.float()
    _patch_fused_experts()
    dm.eval()
    wrap = DFlashModel(dm, block_size=BLOCK, num_anchors=1)
    wrap.eval()
    reuse = DSV41TargetReuse.from_pretrained(TARGET, [28, 32, 36], [28, 32, 36], 512, device="cpu")
    wrap.attach_target_indexers(reuse.indexers())
    wrap.attach_target_kv_latents(reuse.kv_modules())
    return wrap, lm_head, tnorm


def load_sample(path):
    with safe_open(path, "pt") as h:
        ids = h.get_tensor("input_ids").long()
        hidden = [h.get_tensor(f"h{L}") for L in CAPTURE_LAYERS]
        final = h.get_tensor("final")
        P = int(h.get_tensor("prompt_len").item())
    return ids, hidden, final, P


def select_samples(root, names):
    root = Path(root).resolve()
    if not names or len(set(names)) != len(names):
        raise ValueError('explicit unique sample filenames required')
    result = []
    for name in names:
        if Path(name).name != name or not name.endswith('.safetensors'):
            raise ValueError('sample must be an explicit .safetensors basename')
        path = root / name
        if not path.is_file() or path.resolve().parent != root:
            raise ValueError(f'sample not found in dump directory: {name}')
        result.append(path)
    return result


def bounded_anchors(ids, hidden, final, prompt_len, start, stop, depth_max=5,
                    max_context=2048, max_anchors=16):
    if ids.ndim != 1 or final.ndim != 2 or any(h.ndim != 2 for h in hidden):
        raise ValueError('expected ids [T], hidden/final [T,D]')
    T = len(ids)
    if final.shape[0] != T or any(h.shape[0] != T for h in hidden):
        raise ValueError('sample sequence dimensions differ')
    if not 1 <= depth_max < BLOCK or not 1 <= prompt_len < T:
        raise ValueError('invalid depth or prompt boundary')
    if T > max_context:
        raise ValueError(f'sample has {T} tokens, exceeds explicit context guard {max_context}')
    if not prompt_len <= start < stop <= T - depth_max:
        raise ValueError('anchors must be within continuation and have complete depth labels')
    if stop - start > max_anchors:
        raise ValueError('anchor range exceeds explicit max-anchors guard')
    return torch.arange(start, stop)


@torch.no_grad()
def score_teacher_forced(wrap, lm_head, tnorm, ids, hidden, final, prompt_len, depth_max=5, *, anchors, chunk_size=4):
    """Teacher-forced scoring (same as score_dfly2.py)."""
    T = ids.shape[0]
    anchors_all = anchors
    if anchors_all.numel() == 0:
        return torch.zeros(0, depth_max, dtype=torch.bool), None
    
    input_ids = ids.view(1, T)
    hl = [h.view(1, T, -1).to(torch.bfloat16) for h in hidden]
    last = final.view(1, T, -1).float()
    loss_mask = torch.zeros(1, T, dtype=torch.long)
    loss_mask[0, prompt_len:] = 1
    
    out_corr = []
    out_logits = []
    
    # Process in chunks to manage memory
    if chunk_size < 1:
        raise ValueError('chunk size must be positive')
    for lo in range(0, anchors_all.numel(), chunk_size):
        anc = anchors_all[lo: lo + chunk_size].view(1, -1)
        wrap.num_anchors = anc.shape[1]
        keep = torch.ones_like(anc, dtype=torch.bool)
        
        dh, ap, km, nb = wrap._draft_backbone(
            input_ids, hl, loss_mask, injected_anchors=anc, injected_keep_mask=keep,
            last_hidden_states=last, target_norm=tnorm)
        
        lab = ap.unsqueeze(-1) + torch.arange(BLOCK).view(1, 1, -1)
        tgt = input_ids.gather(1, lab.clamp(max=T - 1).view(1, -1)).view(1, nb, BLOCK)
        prev = torch.cat([input_ids.gather(1, ap).unsqueeze(-1), tgt[:, :, :-1]], dim=-1)
        
        logits = wrap._compute_draft_logits(dh, lm_head, prev, nb)
        pred = wrap._greedy_draft_ids(logits, dh, prev.view(1, -1)).view(1, nb, BLOCK)
        
        corr = (pred == tgt)[0, :, 1: depth_max + 1]
        out_corr.append(corr)
        # Store logits for slots 1..depth_max (slot 0 is the anchor, not predicted)
        out_logits.append(logits[0].view(nb, BLOCK, -1)[:, 1: depth_max + 1])  # [nb, depth, V]
    
    return torch.cat(out_corr), torch.cat(out_logits)


@torch.no_grad()
def score_autoregressive(wrap, lm_head, tnorm, ids, hidden, final, prompt_len, depth_max=5, *, anchors):
    """Autoregressive scoring: feed drafted tokens as prev for subsequent slots.
    
    The backbone runs once per anchor (block-parallel). Then correction is applied
    slot-by-slot, feeding each slot's prediction as the next slot's prev token.
    """
    T = ids.shape[0]
    anchors_all = anchors
    if anchors_all.numel() == 0:
        return torch.zeros(0, depth_max, dtype=torch.bool), None, None
    
    input_ids = ids.view(1, T)
    hl = [h.view(1, T, -1).to(torch.bfloat16) for h in hidden]
    last = final.view(1, T, -1).float()
    loss_mask = torch.zeros(1, T, dtype=torch.long)
    loss_mask[0, prompt_len:] = 1
    
    out_corr = []
    out_logits = []
    out_preds = []
    
    chunk_size = 4
    for lo in range(0, anchors_all.numel(), chunk_size):
        anc = anchors_all[lo: lo + chunk_size].view(1, -1)
        wrap.num_anchors = anc.shape[1]
        keep = torch.ones_like(anc, dtype=torch.bool)
        
        # Backbone runs once (block-parallel, same as teacher-forced)
        dh, ap, km, nb = wrap._draft_backbone(
            input_ids, hl, loss_mask, injected_anchors=anc, injected_keep_mask=keep,
            last_hidden_states=last, target_norm=tnorm)
        
        lab = ap.unsqueeze(-1) + torch.arange(BLOCK).view(1, 1, -1)
        tgt = input_ids.gather(1, lab.clamp(max=T - 1).view(1, -1)).view(1, nb, BLOCK)
        
        # Autoregressive: start with bonus token (anchor token)
        prev_tokens = torch.full((1, nb, BLOCK), int(wrap.draft_model.config.mask_token_id),
                                 dtype=torch.long, device=ap.device)
        # Both slot 0 and the first proposal slot condition on the anchor.
        prev_tokens[:, :, :2] = input_ids.gather(1, ap).unsqueeze(-1)
        
        block_corr = []
        block_logits = []
        block_preds = []
        
        for slot in range(1, depth_max + 1):
            # Build prev_token_ids for correction: [1, nb, BLOCK]
            # Only the current slot's prev matters for this slot's correction
            prev_for_correction = prev_tokens.clone()
            
            # Compute logits with teacher-forced style (all slots at once)
            # but using our autoregressive prev tokens
            logits = wrap._compute_draft_logits(dh, lm_head, prev_for_correction, nb)
            logits_slot = logits[0].view(nb, BLOCK, -1)[:, slot]  # [nb, V]
            
            # Greedy prediction for this slot
            all_preds = wrap._greedy_draft_ids(logits, dh, prev_for_correction.view(1, -1))
            pred_slot = all_preds.view(1, nb, BLOCK)[0, :, slot]
            
            # Store
            block_logits.append(logits_slot.unsqueeze(1))  # [nb, 1, V]
            block_preds.append(pred_slot.view(nb, 1))
            
            # Check correctness
            tgt_slot = tgt[0, :, slot]  # [nb]
            correct = (pred_slot == tgt_slot)
            block_corr.append(correct)
            
            # Feed prediction as next slot's prev token
            if slot < depth_max:
                prev_tokens[:, :, slot + 1] = pred_slot
        
        out_corr.append(torch.stack(block_corr, dim=1))  # [nb, depth]
        out_logits.append(torch.cat(block_logits, dim=1))  # [nb, depth, V]
        out_preds.append(torch.cat(block_preds, dim=-1))  # [nb, depth]
    
    return torch.cat(out_corr), torch.cat(out_logits), torch.cat(out_preds)


def analyze_sample(name, corr_tf, logits_tf, corr_ar, logits_ar, preds_ar):
    """Compare teacher-forced and autoregressive results."""
    if corr_tf.ndim != 2 or corr_tf.shape != corr_ar.shape or corr_tf.shape != preds_ar.shape:
        raise ValueError('correctness and predictions must have matching [anchors, depth] shape')
    if logits_tf.shape != logits_ar.shape or logits_tf.shape[:2] != corr_tf.shape:
        raise ValueError('logits must have matching [anchors, depth, vocab] shape')
    n_anchors = corr_tf.shape[0]
    if not n_anchors:
        raise ValueError('empty anchor range')
    depth = corr_tf.shape[1]
    
    # Contiguous prefix length for each mode
    run_tf = torch.cumprod(corr_tf.int(), dim=1)
    len_tf = 1 + run_tf.sum(1).float()
    
    run_ar = torch.cumprod(corr_ar.int(), dim=1)
    len_ar = 1 + run_ar.sum(1).float()
    
    # Per-slot agreement (top-1 token match)
    pred_tf = logits_tf.argmax(dim=-1)  # [nb, depth, V] -> [nb, depth]
    pred_ar = preds_ar  # [nb, depth]
    slot_agree = (pred_tf == pred_ar).float().mean(0)  # [depth]
    
    # Logit margin comparison (top-1 vs top-2 gap)
    def top2_margin(logits):
        values = logits.topk(2, dim=-1).values
        return values[..., 0] - values[..., 1]
    
    margin_tf = top2_margin(logits_tf)
    margin_ar = top2_margin(logits_ar)
    
    # Find earliest divergence per anchor
    first_div = (pred_tf != pred_ar).int().argmax(dim=1)
    first_div_correct = torch.where(
        (pred_tf != pred_ar).any(dim=1),
        first_div,
        torch.full_like(first_div, depth)  # no divergence
    )
    
    # The first incorrect proposal itself still has the same causal predecessor.
    prefix_lengths = run_tf.sum(1)
    causal_slots = torch.arange(depth)[None, :] <= prefix_lengths[:, None]
    error = (logits_tf - logits_ar).abs()
    numerical_diff = error.amax(-1) > 0
    first_numerical = numerical_diff.int().argmax(1)
    return {
        "sample": name,
        "n_anchors": n_anchors,
        "mean_len_tf": round(len_tf.mean().item(), 4),
        "mean_len_ar": round(len_ar.mean().item(), 4),
        "len_gap": round((len_tf - len_ar).mean().item(), 4),
        "slot_agreement": [round(x, 4) for x in slot_agree.tolist()],
        "margin_tf_mean": round(margin_tf.mean().item(), 4),
        "margin_ar_mean": round(margin_ar.mean().item(), 4),
        "prefix_match_rate": round((len_tf == len_ar).float().mean().item(), 4),
        "accepted_prefix_tf": (len_tf-1).int().tolist(),
        "accepted_prefix_ar": (len_ar-1).int().tolist(),
        "first_divergence_slot_1based": [int(x)+1 if x < depth else None for x in first_div_correct],
        "first_logit_divergence_slot_1based": [int(first_numerical[i])+1 if bool(numerical_diff[i].any()) else None
                                                for i in range(n_anchors)],
        "causal_prefix_proposal_agreement": bool((pred_tf[causal_slots] == pred_ar[causal_slots]).all()),
        "causal_prefix_max_logit_abs": float(error[causal_slots].max()),
        "top10_tf": logits_tf.topk(min(10, logits_tf.shape[-1]), dim=-1).indices.tolist(),
        "top10_ar": logits_ar.topk(min(10, logits_ar.shape[-1]), dim=-1).indices.tolist(),
        "top10_logits_tf": logits_tf.topk(min(10, logits_tf.shape[-1]), dim=-1).values.tolist(),
        "top10_logits_ar": logits_ar.topk(min(10, logits_ar.shape[-1]), dim=-1).values.tolist(),
        "logit_max_abs_per_slot": error.amax(-1).tolist(),
        "margins_tf": margin_tf.tolist(),
        "margins_ar": margin_ar.tolist(),
        "first_divergence_slot_dist": [
            round((first_div_correct == i).float().mean().item(), 4) 
            for i in range(depth + 1)
        ],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", required=True)
    ap.add_argument("--out", default="/opt/deepseek-v41/fidelity/results.json")
    ap.add_argument("--sample", action="append", required=True, help="Explicit sample basename; repeat to select multiple")
    ap.add_argument("--anchor-start", type=int, required=True)
    ap.add_argument("--anchor-stop", type=int, required=True, help="Exclusive anchor bound")
    ap.add_argument("--max-context", type=int, default=2048)
    ap.add_argument("--max-anchors", type=int, default=16)
    ap.add_argument("--threads", type=int, default=16)
    a = ap.parse_args()
    
    torch.set_num_threads(a.threads)
    t0 = time.time()
    
    # Validate selection, shapes, context and anchor limits BEFORE model loading.
    selected = []
    for path in select_samples(a.dump, a.sample):
        sample = load_sample(path)
        anchors = bounded_anchors(*sample, a.anchor_start, a.anchor_stop,
                                  max_context=a.max_context, max_anchors=a.max_anchors)
        selected.append((path, sample, anchors))
        log(f'Verified {path.name}: tokens={len(sample[0])}, prompt={sample[3]}, anchors={anchors.tolist()}')
    log("Building model...")
    wrap, lm_head, tnorm = build()
    assert_no_kfd()
    log(f"Built in {time.time()-t0:.0f}s")
    
    results = {}
    for f, sample, anchors in selected:
        name = os.path.basename(f)
        log(f"Processing {name}...")
        
        ids, hidden, final, P = sample
        t1 = time.time()
        
        # Teacher-forced
        corr_tf, logits_tf = score_teacher_forced(wrap, lm_head, tnorm, ids, hidden, final, P, anchors=anchors)
        log(f"  TF done in {time.time()-t1:.1f}s")
        
        # Autoregressive
        t2 = time.time()
        corr_ar, logits_ar, preds_ar = score_autoregressive(wrap, lm_head, tnorm, ids, hidden, final, P, anchors=anchors)
        log(f"  AR done in {time.time()-t2:.1f}s")
        
        # Compare
        analysis = analyze_sample(name, corr_tf, logits_tf, corr_ar, logits_ar, preds_ar)
        analysis['anchors'] = anchors.tolist()
        if analysis['prefix_match_rate'] != 1.0 or not analysis['causal_prefix_proposal_agreement']:
            raise AssertionError('TF/AR contiguous-prefix equivalence failed')
        results[name] = analysis
        log(f"  Analysis: mean_len_tf={analysis['mean_len_tf']}, mean_len_ar={analysis['mean_len_ar']}, "
            f"gap={analysis['len_gap']}, agreement={analysis['slot_agreement']}")
    
    # Save results
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(results, open(a.out, "w"), indent=2)
    log(f"Results saved to {a.out}")


if __name__ == "__main__":
    main()
