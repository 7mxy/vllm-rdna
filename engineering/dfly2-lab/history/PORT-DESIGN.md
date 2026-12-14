# DFly2 port into the V4.1 vLLM fork: design and runbook (lab only)

Started 2026-12-13 07:10Z. Coordinator brief (07:03Z): minimal DFly2 proposer replacing DSpark, depth 3/4/5, reading the
engine's own KV latents and the top-512 picks of L28/32/36. Go/no-go 1 = GPU draft-pass ms and VRAM per GPU vs DSpark;
gate 2 = 16/16 bitwise exactness at depth 5; then c1/c2 A/B vs prod. Prod, its launchers, the frozen copy and the vllm
tree (/opt/deepseek-v41/vllm-rdna, which prod imports live) are never edited. All code lives in
/opt/deepseek-v41/dfly2-data/vllm_dfly2 and is activated only by the lab launcher (DFLY2_ENABLE=1 via /opt/deepseek-v41/dfly2-data/hook).

## Reference material
- Upstream vLLM main (sha in upstream-ref/MAIN_SHA) serves DFly2 for Hy4/Hy4-flash: upstream-ref/vllm/models/hy_v4/
  {amd/dfly.py, common/dfly_speculator.py, common/dfly_inputs.py, common/dfly_target_reuse.py}. Hy4's drafter is simpler
  (dense FFN, no mHC, no attentive correction, causal block); only the speculator flow is reused as a reference.
- AngelSpec (clone 9f11dd0): the trained model's exact semantics (models/dflash.py _draft_backbone,
  _apply_hidden_correction; draft/dsv41_mla.py; draft/dsv41_attentive_correction.py; target/dsv41_target.py).

## What one draft step needs (per request, anchor a = position of the bonus token)
1. Anchor token (bonus) and the target's post-norm final hidden at row a-1. propose() receives the post-norm hidden
   (`method: dspark` allocates no MTP residual buffer) = AngelSpec's target_norm(final pre-norm). Source row =
   query_end - num_rejected - 1 (upstream prepare_dfly_inputs); active iff num_sampled > 0.
2. For each draft layer i with target layer t in (28, 32, 36): the context latent rows
   - global: L20's compressed (ratio-1) latent cache (kv source of L20-39) at layer t's top-512 picks for row a-1
     (picks < a; -1 padded);
   - window: layer t's own SWA cache at positions a-128 .. a-1.
   Both are post-RoPE fp8 records; AngelSpec trains on exactly these records (dsv41_target.kv_record), two-segment
   layout (window and global both kept when they overlap).
3. Block: slot 0 = embed(anchor) + MTP fusion(prev hidden), slots 1-5 = embed(mask 128799); positions a..a+5; block
   keys non-causal (causal_block false).
4. Sequential head, slots j = 1..depth: hidden correction (MLP) + attentive correction (context = draft layer 3's latent
   rows, gated causal block read over slots <= j, keys from kv_in(hidden_norm, embed_norm(prev))), then the target LM
   head, argmax. prev(slot 1) = anchor, prev(slot j) = draft j-1. No confidence head in this checkpoint (none of its
   2392 tensors is one).

## Engine facts (fork amd/rocm.py, attention.py)
- top-k buffer: one shared `topk_indices_buffer` [max_tokens, 512] int32 of LOGICAL positions; each index layer
  (2, 8, 14, 20, 24, 28, 32, 36) overwrites it, so L28/32/36 picks must be snapshotted right after their indexer.
  `_sparse_indexer_and_attn` is `@eager_break_during_capture`: a Python wrapper on the L28/32/36 instances runs on
  every step, also under PIECEWISE replay. Snapshot rows + their positions (bounded-replay prefill trims rows).
- logical -> slot: block_table[req, p // bs] * bs + p % bs, per KV group (compressed group of L20, SWA group of t).
- dequant: common/ops/cache_utils.dequantize_and_gather_k_cache handles every record format; viewing the cache as
  one-token pages (block_size 1) with a per-request "block table" of slot ids gathers arbitrary slots.

## Module layout (vllm_dfly2)
- core.py: DFly2Core = AngelSpec DFlashModel/DFly2DraftModel on the device + `step()` over compact gathered context.
  CPU-testable; MoE is pluggable (CPU: per-expert fp32 reference; GPU: fork FP4 MoE).
- moe_fork.py: fork `DeepseekV4MoE` x3 (prefix layer >= 40 -> DSpark expert counts 128 / top-3, FP4, EP 32/rank,
  all-reduce on the real TP group; prod's deterministic draft-MoE hook applies), weights from the DFly2 checkpoint.
- capture.py: top-k snapshot wrapper for target L28/32/36.
- speculator.py: DFly2Speculator(DraftModelSpeculator): no draft attention layers (no draft KV cache), load_model
  builds DFly2Core, propose() gathers context, runs core, returns draft tokens [num_reqs, k]. Eager first.
- install.py (via /opt/deepseek-v41/dfly2-data/hook/sitecustomize.py, DFLY2_ENABLE=1): points DSparkSpeculatorConfig's
  speculator_class at DFly2Speculator; serve with `--speculative-config {"method":"dspark","num_speculative_tokens":5}`.

## VRAM
Prod sits at ~31.7 GB/GPU. DFly2 must replace DSpark: experts EP 32/128 per rank (1.68 GiB) + replicated non-expert
1.52 GiB = ~3.2 GiB/rank, about DSpark's footprint. Measured in the go/no-go window.

## Test plan
- T1 (CPU): core.step on dumped samples (Phase 2) vs score_dfly2 teacher-forced predictions: identical argmax.
- T2 (GPU window, lab arm :18321): boot, proposer runs, draft ms (CUDA events around propose) + VRAM vs DSpark arm.
- T3: 16/16 bitwise vs frozen references at depth 5 (window harness CORRECTNESS_DRIVER).
- T4: c1/c2 A/B vs prod.
