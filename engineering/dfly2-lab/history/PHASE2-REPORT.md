# DFly2 drafter acceptance probe: Phase 2 (dump + CPU scoring), 2026-12-13

**Result.** The Tencent AngelSpec DFly2-B6 drafter works with our quantised IQ2 target (V41-IQ2XS-hybrid-local) without any retraining.
- **At depth 3 it matches DSpark or slightly beats it**: short 3.24 vs 3.10 (+4%), long 2.68 vs 2.58 (+4%).
- **Its advantage is the extra depth.** At depth 5 the accepted length is **4.31 on short prompts and 3.09 on long samples**.
  - Short: +39% over DSpark k3's 3.10.
  - Long: +20% over DSpark's 2.58.

All DFly2 numbers come from a CPU teacher-forced replay of real target hidden states (method below), not from a live engine. Read them as the drafter's quality ceiling on our target, not as a measured speedup.

## What ran
- **GPU window** 04:10:31–04:44:46Z (34 min), through `kp_v41/arm0/window_tune.sh` and `launch/chain_dfly2.sh`.
  - The lab arm ran on :18321 with the prod cand3 env, prefix caching off, `--no-swa-bounded-replay`, DSpark k3, PIECEWISE graphs, and the opt-in dump hook (`hook/kp_dfly2_dump.py`, chained via `hook/sitecustomize.py`).
  - Prod :18320 was restored healthy at 04:44:46Z (HTTP 200).
  - Prod launchers and the frozen copy were not modified.
  - W1: 16 gate prompts (`multi_decode`, 400 tokens, temp 0, ignore_eos) and 2 long chats (long-src8k with 7670 prompt tokens, long-src20k with 21328), each with 500 tokens of greedy output. DSpark acceptance for each request came from `/metrics` counter deltas.
  - W2: a prefill-only re-run of prompt+completion with the hook armed. It dumped TP-rank-0 attention inputs of L20/28/32/36 plus the pre-norm final hidden. That gave 18/18 samples with no skips and 1.8 GB of dump; samples were assembled by `scripts/assemble_dump.py` to another 1.8 GB.
- **CPU scoring** with `scripts/score_dfly2.py`, CPU-only, nice 10, MemAvailable never below 56 GB.
  - Short prompts at stride 2: 198 anchors each, ~6 min per prompt.
  - Long samples at stride 1: 495 anchors each, 12 min (8K) and 18 min (20K).
- **Incident.** The first scorer process (PID 979466) held a KFD context on GPU0 for ~35 min, 04:45–05:20Z. That aborted the tuning thread's FT100.
  - Cause: `torch.cuda.is_available()` calls hipInit, which opens `/dev/kfd` even when HIP/ROCR/CUDA_VISIBLE_DEVICES are all empty.
  - Fix: the scorer now forces all three env vars to empty, stubs every torch.cuda probe, makes lazy init raise, and calls `os._exit(3)` if `/dev/kfd` is ever mapped. I re-verified with rocm-smi `--showpids`. Results for p00–p04 were kept, and the run resumed with `--resume`.

## Method (scorer)
- **Draft model.**
  - AngelSpec `DFly2DraftModel` with the full checkpoint mapped: 2392 tensors, none missing or unused.
  - FP4 experts are dequantised to fp32; non-expert weights are fp32.
  - Embedding, LM head and final norm come from our IQ2 target (`kp-dense.safetensors`).
  - The target KV latents and indexer for layers 28/32/36 are recomputed from the captured attention inputs by AngelSpec `DSV41TargetReuse` (bf16), from our quantised target's weights. This is what AngelSpec training and serving do; the engine's own picks are not reused.
- **Scoring.**
  - For each anchor a: slot 0 = token a, and slots 1..5 predict a+1..a+5 with teacher forcing along the target's greedy text.
  - Accepted length at depth d = 1 + the leading run of correct slots among 1..d. This equals the live accepted length because the target text is greedy (temp 0).
- **DSpark.** Live k3 acceptance on exactly the same texts, in the same engine config (replay off, no prefix cache).

## Results

### Short: 16 gate prompts (~400 generated tokens each)
| | DSpark live k3 | DFly2 d3 | DFly2 d5 |
|---|---|---|---|
| mean accepted length (mean of per-prompt) | **3.10** | **3.24** | **4.31** |
| pooled (DSpark per draft, DFly2 per position) | 2.94 | 3.24 | 4.31 |
| per-pos leading run, slots 1/2/3 | 0.77 / 0.63 / 0.54 | 0.85 / 0.74 / 0.65 | 0.85 / 0.74 / 0.65 / 0.57 / 0.50 |
| conditional per-pos | 0.77 / 0.82 / 0.85 | 0.85 / 0.87 / 0.88 | 0.85 / 0.87 / 0.88 / 0.87 / 0.89 |

### Long: 8K and 21K-token prompts, 500 generated tokens each
| sample | DSpark live k3 | DFly2 d3 | DFly2 d5 | DSpark per-pos | DFly2 per-pos 1..5 |
|---|---|---|---|---|---|
| long-src8k | 2.54 | 2.72 | 3.19 | 0.77/0.50/0.26 | 0.77/0.55/0.39/0.28/0.20 |
| long-src20k | 2.61 | 2.63 | 2.99 | 0.80/0.53/0.29 | 0.77/0.52/0.34/0.21/0.15 |
| **pooled** | **2.58** | **2.68** | **3.09** | 0.78/0.52/0.28 | 0.77/0.54/0.37/0.24/0.17 |

The full per-prompt table is in `compare-all.md`; raw scores are in `phase2-scores-{short,long}.json` and the window record in `window-results.json`.

### Against the prod DSpark reference (2.43, 0.71/0.46/0.26)
- On these short prompts DSpark itself scores higher (3.10) than the prod average. The 400-token ignore_eos completions include several near-repetitive texts (p05/p08/p10 ≥0.94 at every slot for both drafters).
- The long samples are closer to the prod reference (DSpark 2.58).
- The comparison that matters is DFly2 vs DSpark on the same text, which is what is reported here.

## Reading it
1. **Quantised-target compatibility: OK.** Fed by our IQ2/FP8 target's states and weights, DFly2 reaches DSpark-level first-slot acceptance (0.85 short, 0.77 long) with no fine-tuning. Neither the quantised target nor the KV/index reuse from recomputed latents breaks it.
2. **Per-slot quality on long context matches DSpark.** Slots 1–2 are equal; slot 3 is better: 0.37 vs 0.28 on long, 0.65 vs 0.54 on short. The win is in later slots and in depth: the conditional acceptance stays at ~0.66–0.69 on long and ~0.87–0.89 on short out to slot 5.
3. **Rough throughput estimate (not measured).**
   - Accepted tokens per verify step at depth 5 vs DSpark k3: +39% short, +20% long.
   - Costs that eat into this: verify batch 6 rows instead of 4 (on the V4 decode model, ~62.6 ms fixed + 2.8 ms/row, that is ~+6–8% step time); the cost of the DFly2 draft forward (3 MoE layers + hidden/attentive correction over a 6-slot block in one pass, which needs the 512-pick target index at row a-1); and the KV-sharing reads.
   - Plausible net: about +25% short and +10% long at c1, if the draft pass costs about the same as DSpark's.
4. **Caveats.**
   - CPU fp32 replay versus GPU bf16/fp16 kernels.
   - The indexer is recomputed by AngelSpec code, not taken from the engine's own top-k picks.
   - Short prompts were scored at stride 2.
   - n = 2 long samples.
   - All text is greedy.

## Recommendation for next phase (step 3 of the owner's priority list)
- It is worth porting the minimum inference path: a DFly2 proposer in the fork. The work needed:
  - A captured final hidden plus layer-28/32/36 reuse of the engine's own KV latents and top-k buffer. The shared `topk_indices_buffer` is overwritten for each index layer, so it needs a per-layer copy for L28/32/36.
  - Block-parallel draft with depth 5.
  - Rejection bookkeeping like DSpark's.
- First decision gate: measure draft-forward ms on GPU. With a cheap draft (≤ DSpark's), DFly2 d5 is a clear win on short and moderate text and a small win at 20K. If the draft costs much more, depth 4 is the fallback; its leading-run per-pos is 0.57 short and 0.24 long.

## Files
- Everything is under `/opt/deepseek-v41/dfly2-data`: scripts (`score_dfly2.py`, `window_dfly2.py`, `assemble_dump.py`, `compare_dfly2.py`), hook, launch, logs, results.
- Disk: dump and samples 3.6 GB total; NVMe now 97% (28 G free).
- The dump (`dump/`) duplicates `samples/`. I can delete it to recover 1.8 GB; it is my own file and nothing else uses it.
