#!/usr/bin/env python3
"""Controlled substitution: deployed 528-byte MXFP8 global records vs offline 584-style.

The offline acceptance probe (autoregressive_scorer -> DSV41TargetReuse.kv_record,
dsv41_target.py:259) quantizes EVERY context latent in the DeepSeek V4 584-byte
format: channels 0-447 e4m3 with a power-of-two scale per 64, channels 448-511
kept as bf16 RoPE. The deployed V4.1 engine instead stores

  * the shared compressed cache (sparse-pick source) as 528-byte MXFP8: all 512
    dims e4m3, one ue8m0 scale per 32 elements, RoPE dims quantized too
    (flashmla_sparse.py:106-113; cache_kernels.cu:766), and
  * the layer-local SWA cache as the legacy 584-byte format (sparse_swa.py:86).

So the offline GLOBAL segment has strictly different quantization noise than
what the deployed drafter reads. This script re-scores the same captured
continuation with the global segment re-quantized as 528 MXFP8 while the window
segment keeps the 584 record, isolating that one input-construction difference.

Modes:
  baseline     - unpatched 584-style everywhere (sanity: must reproduce the
                 reference run's correctness exactly).
  global-528   - window keeps 584; global segment re-quantized as 528 MXFP8.
  both-528     - window AND global re-quantized as 528 MXFP8 (upper bound of
                 the format effect if the SWA cache were also MXFP8).

CPU-only; blocks GPU init like autoregressive_scorer. Scale rule matches the
engine's ue8m0 convention: exp2(ceil(log2(amax/448))) per group (fp8_utils.py:133).
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

# CPU-only before torch import, same guard as the other harnesses.
for _v in ("HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES"):
    os.environ[_v] = ""

import torch  # noqa: E402

import autoregressive_scorer as scorer  # blocks HIP before importing torch
from controlled_replay import digest


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


_FP8_MAX = 448.0


def quantize_528(x: torch.Tensor, group: int = 32) -> torch.Tensor:
    """Simulate the deployed 528-byte record round trip on all channels.

    x: [..., 512] bf16 pre-quantization latent (RoPE already applied).
    Returns the bf16 dequantized value the deployed gather_fp8_latents would
    hand back: e4m3 per element, one power-of-two ue8m0 scale per `group`
    consecutive channels, amax-ceil rule identical to AngelSpec kv_record and
    the engine's fused quant kernel.
    """
    if x.shape[-1] != 512:
        raise ValueError(f"expected 512-dim latents, got {tuple(x.shape)}")
    xf = x.float()
    grouped = xf.unflatten(-1, (-1, group))
    amax = grouped.abs().amax(-1, keepdim=True).clamp(min=1e-4)
    exponent = torch.ceil(torch.log2(amax * (1.0 / _FP8_MAX)))
    scaled = grouped * torch.exp2(-exponent)
    fp8 = scaled.clamp(-_FP8_MAX, _FP8_MAX).to(torch.float8_e4m3fn)
    out = (fp8.float() * torch.exp2(exponent)).flatten(-2)
    return out.to(x.dtype)


def install_patch(mode: str):
    """Patch DSV41TargetReuse.context_latent for the requested substitution."""
    if mode == "baseline":
        return None
    from angelspec.models.target import dsv41_target as t

    original = t.DSV41TargetReuse.context_latent

    def patched(self, layer, hidden, ctx_doc_ids):
        """[B, 2L, 512]: window latents then global ones (unchanged layout)."""
        self._check_inputs(hidden)
        source = self.kv_source[layer]
        # Recompute the PRE-quantization global latent exactly as _source does.
        part = self.parts[str(source)]
        h = hidden[source]
        bsz, seq_len, _ = h.shape
        positions, _ = self._positions(bsz, seq_len, h.device, ctx_doc_ids)
        cos, sin = self._rope(positions)
        latent = t.rms_norm(
            t._mm_fp32(h, part.compressor_wkv.weight), part.compressor_norm, self.eps
        )
        rotated = t.apply_rope(latent, cos, sin)
        if mode in ("global-528", "both-528"):
            global_latents = quantize_528(rotated)
        else:
            raise ValueError(f"unknown mode {mode}")
        # Index keys/scales are untouched here: this experiment isolates the KV
        # record format, not the indexer score path.
        x = hidden[layer]
        window = self.window_latents(layer, x, cos, sin)
        if mode == "both-528":
            # Window segment re-quantized too: undo nothing, just re-record the
            # window's pre-quantization latent in 528 style. Recompute it.
            wpart = self.parts[str(layer)]
            w_latent = t.rms_norm(wpart.wkv(x), wpart.kv_norm, self.eps)
            window = quantize_528(t.apply_rope(w_latent, cos, sin))
        return torch.cat([window, global_latents.to(window.dtype)], dim=1)

    t.DSV41TargetReuse.context_latent = patched
    return original


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", required=True, choices=["baseline", "global-528", "both-528"])
    ap.add_argument("--sample", required=True)
    ap.add_argument("--dump", type=Path, required=True)
    ap.add_argument("--anchor-start", type=int, required=True)
    ap.add_argument("--anchor-stop", type=int, required=True)
    ap.add_argument("--max-anchors", type=int, required=True)
    ap.add_argument("--max-context", type=int, default=2048)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--chunk", type=int, default=32)
    ap.add_argument("--baseline", type=Path, default=None,
                    help="optional baseline JSON (same scorer/anchors) to pair against")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)

    restore = install_patch(args.mode)
    path, = scorer.select_samples(args.dump, [args.sample])
    ids, hidden, final, p = scorer.load_sample(path)
    anchors = scorer.bounded_anchors(ids, hidden, final, p, args.anchor_start,
        args.anchor_stop, max_context=args.max_context, max_anchors=args.max_anchors)
    if int(anchors[0]) != p or int(anchors[-1]) != len(ids) - 6:
        raise ValueError("substitution requires ALL eligible anchors of this continuation")
    wrap, head, norm = scorer.build()
    torch.set_num_threads(args.threads)
    scorer.log(f"mode={args.mode} threads={torch.get_num_threads()} chunk={args.chunk}")

    correctness = []
    for start in range(0, len(anchors), args.chunk):
        chunk = anchors[start:start + args.chunk]
        corr, logits = scorer.score_teacher_forced(wrap, head, norm, ids, hidden,
            final, p, anchors=chunk, chunk_size=args.chunk)
        correctness.append(corr)
        del logits
        scorer.log(f"anchors {chunk.tolist()} complete")
    corr = torch.cat(correctness)

    depth = corr.shape[1]
    slot_rates = [round(float(corr[:, s].float().mean()), 6) for s in range(depth)]
    runs = []
    for row in corr.tolist():
        n = 0
        for v in row:
            if not v:
                break
            n += 1
        runs.append(n)
    result = dict(
        mode=args.mode, sample=str(path), sample_sha256=digest(path),
        prompt_tokens=p, total_tokens=len(ids), anchors=int(len(anchors)),
        anchor_start=int(anchors[0]), anchor_stop=int(anchors[-1]) + 1,
        depth=depth, slot_correctness_rates=slot_rates,
        mean_leading_run_d3=round(sum(min(r, 3) for r in runs) / len(runs), 6),
        mean_leading_run_d5=round(sum(min(r, 5) for r in runs) / len(runs), 6),
        correctness=corr.int().tolist(),
        scorer_sha256=digest(Path(scorer.__file__)),
        arithmetic="AngelSpec CPU reference; teacher-forced contiguous prefixes",
        substitution=("none" if args.mode == "baseline" else
                      "global segment re-quantized as deployed 528-byte MXFP8 "
                      "(all 512 dims e4m3, ue8m0 per 32)" +
                      ("; window segment too" if args.mode == "both-528" else "")),
    )
    if args.baseline is not None and args.baseline.is_file():
        base = json.loads(args.baseline.read_text())
        if base.get("sample_sha256") != result["sample_sha256"]:
            raise ValueError("baseline sample mismatch")
        bcorr = torch.tensor(base["correctness"], dtype=torch.bool)
        if bcorr.shape != corr.shape:
            raise ValueError("baseline anchor/correctness shape mismatch")
        diff = bcorr != corr
        result["paired_vs_baseline"] = dict(
            baseline=str(args.baseline),
            slots_flipped=int(diff.sum()),
            anchors_changed=int(diff.any(dim=1).sum()),
            per_slot_flip=[int(diff[:, s].sum()) for s in range(depth)],
            baseline_mean_leading_run_d5=base.get("mean_leading_run_d5"),
        )
    args.out.write_text(json.dumps(result, indent=2))
    scorer.assert_no_kfd()
    scorer.log({k: v for k, v in result.items() if k != "correctness"})


if __name__ == "__main__":
    main()