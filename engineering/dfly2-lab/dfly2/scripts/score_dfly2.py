#!/usr/bin/env python3
"""CPU teacher-forced acceptance scorer for the AngelSpec DFly2 DeepSeek-V4.1-Flash drafter.

Run with the dfly2 venv, AngelSpec on PYTHONPATH, from outside the clone:
  HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= CUDA_VISIBLE_DEVICES= PYTHONPATH=/opt/deepseek-v41/AngelSpec nice -n 10 \
    /opt/deepseek-v41/dfly2-data/venv/bin/python /opt/deepseek-v41/dfly2-data/scripts/score_dfly2.py --dump DIR [--out J]
  ... --synthetic        (random hidden states, plumbing check only)

Sample file (one .safetensors per request, written by the lab dump hook):
  input_ids [T] int64, h20/h28/h32/h36 [T,5120] bf16 = attention inputs (attn_norm output that
  self.attn receives) of target layers 20/28/32/36, final [T,5120] bf16 = pre-norm hidden that
  the target's final norm reads (hc-collapsed), prompt_len [1] int64.

For each anchor a in [prompt_len, T-1-depth]: slot 0 = token a, slot j predicts token a+j with
the teacher-forced previous token (= the served chain along the accepted prefix, so the
leading-run acceptance is exact). Context = target rows < a (KV of L20 shared latent + window of
the paired layer, indexer top-512 picked for row a-1), as in AngelSpec training/serving.
Accepted length at depth d = 1 + leading run of correct slots among 1..d.
"""
import os
# CPU-only: never open a KFD/HIP context (an empty HIP_VISIBLE_DEVICES alone still did on ROCm).
for _v in ("HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES"):
    os.environ[_v] = ""
import argparse
import glob
import json
import os
import sys
import time

import torch
import torch.nn as nn


def _no_gpu(*a, **k):
    raise RuntimeError("score_dfly2 is CPU-only: GPU init blocked")


# torch.cuda.is_available()/device_count() call hipInit, which opens /dev/kfd and shows up as a GPU
# process (blocks the GPU owner) even with *_VISIBLE_DEVICES empty. Stub every probe.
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
        enable_confidence_head=False,  # not in the release; does not change greedy drafts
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
            return "SKIP"  # image-token router bias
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
                    parts = k.split(".")  # model.layers.L.ffn.experts.E.wN.weight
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
    # Zen2 CPU has no bf16 GEMM: compute in fp32. Routed experts stay bf16 in RAM (27 GB) and
    # are widened per active expert inside FusedExpertProj (patched below); the rest goes fp32.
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


@torch.no_grad()
def score_sample(wrap, lm_head, tnorm, ids, hidden, final, prompt_len, depth_max=5, chunk=32, stride=1):
    """Returns per-anchor correctness [N, depth_max] bool."""
    T = ids.shape[0]
    anchors_all = torch.arange(prompt_len, T - depth_max, stride)
    if anchors_all.numel() == 0:
        return torch.zeros(0, depth_max, dtype=torch.bool)
    input_ids = ids.view(1, T)
    hl = [h.view(1, T, -1).to(torch.bfloat16) for h in hidden]
    last = final.view(1, T, -1).float()
    loss_mask = torch.zeros(1, T, dtype=torch.long)
    loss_mask[0, prompt_len:] = 1
    out = []
    for lo in range(0, anchors_all.numel(), chunk):
        anc = anchors_all[lo: lo + chunk].view(1, -1)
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
        out.append(corr)
    return torch.cat(out)


def summarize(corr, depths=(3, 5)):
    res = {"anchors": int(corr.shape[0])}
    if corr.shape[0] == 0:
        return res
    run = torch.cumprod(corr.int(), dim=1)  # leading run indicator
    for d in depths:
        acc = 1 + run[:, :d].sum(1).float()
        res[f"mean_len_d{d}"] = round(acc.mean().item(), 4)
    # conditional per-position acceptance: P(slot j ok | slots < j ok)
    cond = []
    prev_ok = torch.ones(corr.shape[0], dtype=torch.bool)
    for j in range(corr.shape[1]):
        n = prev_ok.sum().item()
        ok = (prev_ok & corr[:, j]).sum().item()
        cond.append(round(ok / n, 4) if n else None)
        prev_ok = prev_ok & corr[:, j]
    res["per_pos_cond"] = cond
    res["per_pos_marginal"] = [round(x, 4) for x in corr.float().mean(0).tolist()]
    return res


def load_sample(path):
    with safe_open(path, "pt") as h:
        ids = h.get_tensor("input_ids").long()
        hidden = [h.get_tensor(f"h{L}") for L in CAPTURE_LAYERS]
        final = h.get_tensor("final")
        P = int(h.get_tensor("prompt_len").item())
    return ids, hidden, final, P


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump")
    ap.add_argument("--out", default="/opt/deepseek-v41/dfly2-data/phase2-scores.json")
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--chunk", type=int, default=32)
    ap.add_argument("--only", default="")
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--resume", action="store_true", help="skip samples already in --out")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    t0 = time.time()
    wrap, lm_head, tnorm = build()
    assert_no_kfd()
    log("built in %.0fs (no kfd mapping)" % (time.time() - t0))
    if a.synthetic:
        T, P = 300, 200
        g = torch.Generator().manual_seed(0)
        ids = torch.randint(0, 120000, (T,), generator=g)
        # attention inputs are attn_norm outputs: RMS ~ |attn_norm.weight|; scale random rows so
        # AngelSpec's _check_inputs (hidden/attn_norm RMS ~ 1) passes
        from safetensors import safe_open as so
        hidden = []
        with so(os.path.join(TARGET, "kp-dense.safetensors"), "pt") as h:
            for L in CAPTURE_LAYERS:
                w = h.get_tensor(f"layers.{L}.attn_norm.weight").float()
                hidden.append((torch.randn(T, 5120, generator=g) * w).to(torch.bfloat16))
        final = torch.randn(T, 5120, generator=g).to(torch.bfloat16)
        t1 = time.time()
        corr = score_sample(wrap, lm_head, tnorm, ids, hidden, final, P, chunk=a.chunk)
        log("synthetic: %d anchors in %.1fs" % (corr.shape[0], time.time() - t1), summarize(corr))
        return
    files = sorted(glob.glob(os.path.join(a.dump, "*.safetensors")))
    if a.only:
        files = [f for f in files if a.only in os.path.basename(f)]
    results, allc = {}, []
    if a.resume and os.path.exists(a.out):
        results = {k: v for k, v in json.load(open(a.out)).items() if not k.startswith("_")}
        log("resume: skipping", sorted(results))
        for k in results:
            cp = os.path.splitext(a.out)[0] + ".corr." + k.replace(".safetensors", ".pt")
            if os.path.exists(cp):
                allc.append(torch.load(cp))
    for f in files:
        if os.path.basename(f) in results:
            continue
        ids, hidden, final, P = load_sample(f)
        t1 = time.time()
        corr = score_sample(wrap, lm_head, tnorm, ids, hidden, final, P, chunk=a.chunk, stride=a.stride)
        assert_no_kfd()
        s = summarize(corr)
        s.update(T=int(ids.shape[0]), prompt_len=P, secs=round(time.time() - t1, 1))
        results[os.path.basename(f)] = s
        allc.append(corr)
        torch.save(corr, os.path.splitext(a.out)[0] + ".corr." + os.path.basename(f).replace(".safetensors", ".pt"))
        log(os.path.basename(f), s)
        json.dump(results, open(a.out, "w"), indent=1)
    if allc:
        results["_overall"] = summarize(torch.cat(allc))
        results["_overall"]["note"] = "pooled over samples with saved corr tensors: %d of %d" % (len(allc), len(results))
        log("OVERALL", results["_overall"])
    json.dump(results, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
