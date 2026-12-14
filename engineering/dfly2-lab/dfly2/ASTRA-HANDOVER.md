# ASTRA-HANDOVER — DFly2 on RDNA2 (gfx1030)

Scope: the hard, unresolved architectural and kernel problems only. Routine
arm launching, restoration, and completed investigations are deliberately
omitted; see `RUNLOG.md` for the experiment log. All paths are absolute on
`inference-host`. Nothing here is a production approval.

## 0. Environment and measured state

Hardware / topology
- 4x Radeon Pro V620, `gfx1030` (RDNA2, wave64, no matrix/MFMA cores), 31.98 GiB
  per GPU, TP4/EP4. Live decode attention head count is **H=16 per rank**
  (64 heads / TP4). Live sparse-MLA decode split count is
  `default_splits(rows, H) = max(1, min(32, 288 // (rows * (H/4))))`, i.e.
  B=4 -> **18**, B=6 -> 12, B=8 -> 9. This was the root of the width-parity bug
  (see `csrc/rocm/rdna/dsv4/sparse_mla_decode.cu`).
- Production `dsv4-c2`: model `V41-IQ2XS-hybrid-local`, `max-model-len 450560`,
  KV pool **477,998 tokens**, DSpark depth 3, PIECEWISE graphs
  `[1,2,4,8,12,16]`, `--cpu-offload-gb 0`, EPOOL_GB=25.
- Production measured with the lab driver: C1 **31.7 tok/s**, C2 agg **45.8**,
  73.0 ms/step, accept 0.44, tokens/step 2.32; prefill 404/525/516 tok/s at
  2K/8K/32K.

Lab arms (`/opt/deepseek-v41/lab/dfly2/launch/phase2.py`)
- Guarded harness: `.../kp_v41/arm0/window_tune.sh`; launcher
  `launch/window_phase2.sh`; driver `/opt/deepseek-v41/ar-opt/finetune/window_driver.py`.
- Arms: `dspark3n/5n` (eager), `dspark3g/5g` (PIECEWISE), `dfly2-5n`
  (native attention, no slot correction), `dfly2-5s` (slot correction),
  `dspark3-match` (forced-proposal control).
- **Critical invariant**: `launch/sitecustomize.py` `OverlayFinder` preempts
  the frozen combo's `vllm.v1.worker.gpu.model_runner` hook. It must chain
  `_HOOKS[RUNNER_NAME]` in `OverlayLoader.exec_module`, otherwise
  `kp_v41_iqcache`/`kp_v41_trimcache` silently disappear and the lab runs
  ~60% slower than production (19.2 vs 31.0 tok/s). Regression:
  `test_overlay_loader_applies_frozen_runner_hook_once`.

Corrected matched baselines (all with iqcache + native exact attention)
- DSpark d3: C1 31.0/32.5, C2 46.0, 75.7 ms/step, accept 0.45, 2.35 tok/step.
- DFly2 d5 (`dfly2-retry29`): C1 13.1/13.6, C2 17.5, **168.0 ms/step**,
  accept 0.24, **2.20 tok/step**.
- DFly2 d5 + slot correction (`dfly2-retry30`): C1 **13.5/13.9**, C2 agg
  **20.7**, **161.2 ms/step**, accept 0.24, 2.19 tok/step. Acceptance is
  identical to retry29, so the -4.0% C1 / -17% C2 latency is a pure
  correction-cost win.
- Historical DFly2 eager was 206 ms/iteration / 11.1 tok/s before iqcache; do
  not use those as baselines.

Latency breakdown — measured (`dfly2-retry31`, `DFLY2_TIME=1`, 1,720
proposals, CUDA events around the drafter phases; instrumentation syncs per
proposal, so use the clean `c1.txt` for throughput):
- MTP fusion: **3.0 ms**
- backbone (3 private layers, attention + MoE): **25.4 ms**
- correction (slot-corrected, 5 incremental steps): **19.3 ms**
- output head / pick: **4.9 ms**
- drafter total: **53.9 ms**
- clean iteration: 165.0 ms/step, accept 0.24, 2.21 tok/step.
- Target verification by subtraction: **~111 ms/step** (dominant). DSpark d3
  target-only is 75.7 ms/step at B=4; DFly2 verifies B=6 and pays for the two
  extra rows plus the same target path.
- Implication: optimising only the 54 ms drafter cannot beat DSpark's 75.7
  ms/step; the B=6 target verification cost and/or acceptance must also move.
  The largest drafter items are backbone 25.4 and correction 19.3 ms.
- `native_profile.py:install_ranges(model)` is still available for finer
  attention/expert labels; the phase timing above is the measured baseline.

## 1. Genuinely native, fused, block-parallel DFly2 drafter (gfx1030)

Current architecture
- `speculator.py:DFly2Speculator.propose` -> `_propose` -> adapter ->
  `draft_core.py:DFly2Core.forward`.
- `DFly2Core.forward` (draft_core.py:64-118):
  1. `ids = [bonus, mask, mask, ...]` (block 6); `noise = embed_tokens(ids)`.
  2. `delta = model.mtp_fusion(noise[:, :1], prev_hidden[:, None], 6)`;
     add `delta[:,0]` to slot 0 noise.
  3. **one** backbone call `model(draft_input_ids=None, ..., noise_embedding=noise,
     sparse_kv_indices=[x.keys for x in layers], context_latents=[x.latent ...])`
     over all 6 slots and 3 private layers.
  4. `hidden_correction` called **once per proposal slot** (5 times) over the
     whole 6-slot block (`prev` placeholders), then `pick_tokens`/`head`.
- The backbone is block-parallel, but correction, output-head projection, and
  the greedy chain are serial per slot. `slot_correction.py` removes the
  redundant full-block correction recomputation; it does not remove the serial
  output-head projection or the 5 sequential steps.

Captured real tensors (from `results/phase2-dfly2-5n-yy54i5_v/replay/draft-*.pt`)
- `bonus/anchors/active` `(1,)` int64/bool; `normalized_hidden (1,5120)` bf16
  stride `(5120,1)`.
- `positions (6,)` int64; `input_ids (6,)` int32.
- Per private layer (`layers[i]`, 3 layers):
  - latent `(1,640,512)` bf16 stride `(327680,512,1)`
  - keys/valid `(1,6,646)` int32 stride `(3876,646,1)` (two tensors)
- `hidden_correction` activations: 5 calls, inputs two `(1,6,5120)` bf16,
  output `(1,6,5120)` bf16 stride `(30720,5120,1)`.
- `proposals (5,)` int64.

Hardware constraints
- gfx1030 has no MFMA; BF16/FP16 math runs on vector ALUs. Wave64, 64 KiB LDS
  per CU (16 KiB default per workgroup), limited VGPR file. A fused block
  kernel must stay within 16 KiB LDS or opt into more via attributes, and
  cannot rely on CDNA MFMA tiling. Block=6 is small: tile M=6 wastes most
  16x16-style tiles; shape-specific GEMV/GEMM (M<=8) is required.

Reusable kernels
- `vllm/model_executor/layers/fused_moe/experts/rdna2_mxfp4_moe.py`
  (`_block_size_m` picks 2 for M=6; gate/up already packed+fused SwiGLU;
  down output FP16 with packed CAS atomics).
- `csrc/rocm/rdna/dsv4/mxfp4_dot2_moe.cu` (Kchunk 256, lines 51, 212-234).
- `kp_v41_iq`, `kp_v41_gemv`, `kp_v41_hotcold`, `kp_v41_iqcache`,
  `kp_v41_compmm`, `kp_v41_attn_replay` in
  `/opt/deepseek-v41/kernels/kp_v41/`.

Unresolved questions
- Can MTP fusion + 3 private layers + correction + head be fused into one
  launch (or 2-3) for M=6, and does the LDS/register budget allow it?
- Is the serial 5-slot greedy chain fundamental (each slot's token feeds the
  next embedding), or can a block-parallel correction + batched argmax produce
  all 5 slots at once with only the token feedback serialized?
- What is the actual kernel-launch and TP-collective count per iteration?
  (Needs the profile arm; do not guess.)

Minimal reproducer
- `test_draft_core_cpu.py` + `test_slot_correction_cpu.py` run the real
  `DFly2Core`/`GatedSlotCorrection` on CPU with `TinyBackbone`.
- GPU: load one `draft-*.pt`, instantiate the drafter via
  `fork_model.build_fork_core`, and time `core.forward` under
  `torch.profiler` without the target. Use `native_profile.install_ranges`.

Expected benefit (not measured): fusing the 5 correction passes into the
incremental form removes 4 of 5 correction GEMMs; a block-parallel head would
remove 4 serial head projections. Target: DFly2 iteration from 168 ms toward
the ~120 ms break-even implied by 2.20 tok/step vs 31.3 tok/s DSpark.

Validation
```
cd /opt/deepseek-v41/lab/dfly2
PYTHONPATH=$PWD:/opt/deepseek-v41/AngelSpec /opt/deepseek-v41/dfly2-data/venv/bin/python -B -m unittest test_draft_core_cpu test_slot_correction_cpu -v
# GPU arm: dfly2-5s / dfly2-5n via launch/phase2.py, guarded window, parity PASS
```

## 2. Reuse kp_v41 quantised expert kernels for DFly2 private experts

Current architecture
- `fork_model.py:DraftMoE` wraps the fork's `DeepseekV4MoE`; three private
  layers (40..42) with 32 routed experts/rank, unfused shared-expert path.
- `fork_model.build_fork_core` builds under `set_model_tag("dfly2_head")` and
  loads only private tensors; the shared target embedding is aliased.
- Experts currently run through `rdna2_mxfp4_moe.py` (packed FP4) on the
  fork's MoE path, not through the kp_v41 hot/cold or IQ kernels.

Reusable kernels
- `kp_v41_iq.py` (`install_apply`, `install_method`, iterator filter),
  `kp_v41_hotcold.py` (hot/cold residency), `kp_v41_iqcache.py` (LRU/LFU
  expert cache on `GPUModelRunner.execute_model`), `kp_v41_gemv.py`.
- `rdna2_mxfp4_moe.py:209-311` (activation BF16->FP16, routing alignment,
  packed w13 GEMM + fused SwiGLU, FP16 down output, CAS atomics).

Known correctness constraints
- Target verifier is authoritative; drafter proposal IDs may change under
  lossy quantisation only if acceptance economics improve and target parity
  still passes. Keep router/attention/norm/MTP fusion at original precision
  initially. Isolated replay comparison: `scripts/score_dfly2.py` and
  `scripts/compare_target_traces.py`.

Unresolved questions
- Does `kp_v41_iqcache` cover the DFly2 private layers, or only target layers?
  (It installs on `GPUModelRunner.execute_model`; verify the drafter's expert
  accesses hit the same cache.)
- Can the packed MXFP4 w13/down kernels be called directly with the draft's
  FP16 activations without the fork MoE wrapper and its zeroed buffers?
- What is the real per-expert latency at M=6 on gfx1030?

Reproducer
- Use captured `layers[i].latent/keys` and `normalized_hidden` from a
  `draft-*.pt`; call the expert kernel directly for M=6 and compare against
  the current `DraftMoE` output bitwise (BF16), then time both.

Expected benefit: gate/up is already fused; the win is removing wrapper
allocations/zeros, split-K atomics, and host<->device expert movement, not a
new arithmetic path. Quantify before claiming.

Validation
```
PYTHONPATH=$PWD:/opt/deepseek-v41/AngelSpec /opt/deepseek-v41/dfly2-data/venv/bin/python -B scripts/score_dfly2.py --dump <dumpdir> --out /tmp/score.json
```

## 3. Eliminate unnecessary TP collectives and launches

Current architecture
- The drafter's 3 private layers run under
  `set_forward_context(None, ..., num_tokens=num_reqs*6, cudagraph_runtime_mode=NONE)`.
- Each layer has attention + MoE; the fork MoE does routing, shared experts,
  and EP collectives. `kp_v41_ag` replaces all-gather with kp_a2a; `kp_v41_dmaar`
  provides DMA all-reduce; `kp_v41_compmm` fuses compressor matmuls.
- Production logs show `kp-v41-attnreplay` records/replays attention segments
  and `kp-v41-iqcache` manages expert residency.

Unresolved questions
- Exact number of TP collectives per DFly2 iteration and their bytes; which are
  redundant for a 6-token block.
- Can the three private layers share one all-gather/reduce-scatter instead of
  per-layer collectives?
- Can the drafter use `CUDAGraphMode.PIECEWISE` for the backbone while keeping
  the correction/head eager? (Problem 4.)

Reproducer: `native_profile.py` role labels + a bounded `torch.profiler` run of
one `propose` on captured inputs; count `nccl`/`kp_a2a` ops and launches.

Expected benefit: unknown until counted; a 92 ms drafter with ~3 layers x
several collectives per layer suggests launch/collective overhead is material.

## 4. Graph-compatible DFly2 with correct shared-index/target state

Current architecture
- `runner_overlay.py` rewrites `GPUModelRunner.execute_model`/`sample_tokens`:
  always calls `speculator.begin_target_step()` / `end_target_step()` around
  the target forward when the speculator has them, and selects
  `draft_hidden_states` for DFly2. `trace_target` is only inserted when
  `DFLY2_REPLAY_DIR` is set.
- `capture.py:TargetPickCapture` (begin/end/publish/record_shared/record/select)
  captures shared indexer top-k; `context.py:assemble_step` builds the
  `CompactLayer` context; `speculator.begin_target_step`/`end_target_step`
  manage generation-scoped provenance.

Failed approaches
- Installing `trace_target` unconditionally broke PIECEWISE capture (Python
  context manager inside the model call) -> lab graph runs were slower.
- Removing the wrapper entirely restored graphs but dropped
  `begin_target_step`/`end_target_step` and the `draft_hidden_states`
  override -> DFly2 acceptance 0.00 (retry28). Both are functional, not
  diagnostic.

Unresolved questions
- Which parts of the drafter are graph-capturable? The backbone is a normal
  model forward; correction/head are Python loops with token feedback.
- Does `kp_v41_attn_replay` replay the native `kp_attn.decode` op correctly
  under PIECEWISE, and does the shared-index capture state survive replay
  (generation-scoped buffers, no host sync)?
- Can the target verification forward use PIECEWISE while the drafter stays
  eager, and is that the right split?

Reproducer: run `dfly2-5n` with `--compilation-config` PIECEWISE and the
functional hooks, but no tracing; verify acceptance nonzero and inspect
`kp-v41-attnreplay replay/record/eager` counters and actual graph replay, not
just "Capturing CUDA graphs 6/6".

Validation: parity PASS + sustained acceptance + `c1.txt` ms/step; compare
against retry29 eager 168.0 ms/step.

## 5. Packed MXFP4, mixed IQ3, IQ2_XXS drafter execution

Known data (`results/phase2b-draft-storage-headers-20261213.json`)
- ~3.0486 GiB/rank balanced EP4/shared TP4 estimate; measured ~3.12 GiB.
- Packed expert weights 1.5820 GiB + scales 0.0989 GiB/rank.
- Attention 0.7075 GiB, correction 0.4983 GiB, MTP fusion 0.0977 GiB.
- Idealized expert-only IQ3/IQ2 savings 0.3955/0.7910 GiB/rank before metadata;
  quantisation alone cannot reach 1.2-1.6 GiB without also addressing replicated
  attention/correction storage.

Constraints
- Keep router, attention, norms, MTP fusion at original precision initially.
- `rdna2_mxfp4_moe.py` already packs FP4 and fuses gate/up; the remaining
  levers are IQ3/IQ2 expert formats, scale layout, and down-projection
  precision. gfx1030 lacks MFMA; dequant+dot must be vectorised and LDS-aware.

Unresolved questions
- Which existing kp_v41 IQ kernels accept the DFly2 expert shapes
  (hidden 5120, intermediate 2304? verify from config) at M=6?
- Does IQ3/IQ2 reduce physical VRAM after allocator reservations, or only
  packed storage?
- Acceptance impact at depth 5 with target-authoritative verification.

Reproducer: captured-input expert microbench (Problem 2) + `score_dfly2.py`
acceptance on a dump, before any full reload.

Expected benefit: up to ~0.4-0.8 GiB/rank packed savings (idealized, not
measured) and possible bandwidth reduction; latency effect must be measured.

## 6. Recover 450,560-token context capacity with DFly2

Current state
- Production DSpark d3: 450,560 ctx, KV 477,998, no CPU offload.
- DFly2 adds ~3.12 GiB/rank drafter allocation; historical long-context
  qualification is incomplete. The lab 34,816-ctx arms are not evidence for
  450K.

Unresolved questions
- Exact VRAM split: packed weights vs runtime transformations vs replicated
  tensors vs workspaces vs allocator reservation vs graph memory (0.7 GiB
  observed for DSpark PIECEWISE).
- Can DFly2 run at 450K with `--cpu-offload-gb 0` after expert compression, or
  is a small offload unavoidable?
- Does `kp_v41_iqcache`/`trimcache` interact with long-context KV growth?

Reproducer: `native_profile.parameter_inventory(model, out)` for a
storage-deduplicated inventory (excludes shared target embedding; does not
count native workspaces). Pair with `rocm-smi` and allocator stats.

Validation: staged 59K/128K/200K/320K/450K boots, `v41_correctness` + parity,
and `GPU KV cache size` must remain 477,998 at 450,560.

Expected benefit: restore the production context guarantee; no throughput
claim without measurement.

## 7. Applicable Strata / MI-Scream optimisations

Status: implementations have **not** been located or evaluated in this
workspace. Do not port Qwen/CDNA-specific kernels blindly.

What to look for
- RDNA2 wave64 GEMV/GEMM tiling for M<=8, LDS-staged dequant, packed FP4/IQ
  dot products, fused activation, persistent/work-stealing split-K with
  deterministic reduction order, and C++ launch orchestration.
- The exact-split requirement is non-negotiable: any split-K change must
  reproduce `default_splits(rows,H)` geometry for rows<=4 or prove bitwise
  equality; see `launch/rdna2_attn_native.py` and
  `launch/rdna2_attn_chunk.py` for the established exact reference.

Unresolved: which Strata/MI-Scream kernels exist locally, their licenses,
their wave/tile assumptions, and whether their reduction order matches the
historical width-4 path.

## Appendix A — Exact validation commands

```
# CPU suites (lab root)
cd /opt/deepseek-v41/lab/dfly2
/opt/deepseek-v41/venv/bin/python -B -m unittest test_draft_core_cpu test_slot_correction_cpu test_rdna2_attn_chunk_cpu -v
cd launch && /opt/deepseek-v41/venv/bin/python -B -m unittest test_phase2_preflight -v
DFLY2_TEST_RUNNER=/opt/deepseek-v41/vllm-rdna/vllm/v1/worker/gpu/model_runner.py \
  /opt/deepseek-v41/venv/bin/python -B -m unittest test_runner_overlay_cpu -v

# Preflight (CPU-only, must be regenerated after any lab edit)
/usr/bin/python3 -IB launch/phase2.py <arm> --maxlen 34816 [--diagnostic] --receipt results/<name>.json

# Guarded window (authorised outage; never run concurrently)
systemd-run --user --unit=dfly2-<name> --collect --property=Type=exec \
  --setenv=XDG_RUNTIME_DIR=/run/user/1000 \
  --setenv=DBUS_SESSION_BUS_ADDRESS=unix:path=/run/user/1000/bus \
  /bin/bash .../launch/window_phase2.sh --authorized-production-outage <arm> 34816 <diagnostic> <sha256>

# Production gate after every window
/usr/bin/python3 -B .../kp_v41/arm0/v41_correctness.py http://127.0.0.1:18320 results/<gate>.json
cd /opt/deepseek-v41/rebase-evidence/performance-implementation-20261129
/usr/bin/python3 -B prefix_probe.py --expect-prefix on --base http://127.0.0.1:18320 \
  --out /tmp/prod-parity --reference P1-prefix-control-001/result.json
```

## Appendix B — Non-negotiable correctness invariants

- Target verifier (`rejection_sampler_utils.py:622-640`) is authoritative;
  greedy accept iff target argmax equals proposal.
- Sparse-MLA decode split geometry must match the historical width-4 path:
  `default_splits(rows,H)` with H=16 -> 18 for rows<=4. Native
  `kp_attn.decode(forced_splits=...)`; chunked reference in
  `launch/rdna2_attn_chunk.py`.
- Indexer top-k 512, canonicalised columns; fixed-order `kp_idx` logits.
- BF16 target path; no logprob tolerances to hide divergence.
- Historical parity: 8 prefix-probe comparisons, token ids AND logprobs
  bitwise, plus sanity 4/4 and deterministic chat/completions.

## Appendix C — File map (hard-problem relevant)

- `draft_core.py:DFly2Core.forward` (backbone once, correction per slot)
- `slot_correction.py:GatedSlotCorrection.step` (incremental correction)
- `speculator.py:DFly2Speculator` (`begin/end_target_step`, `_propose`)
- `fork_model.py:build_fork_core`, `DraftMoE`
- `context.py:assemble_step`, `capture.py:TargetPickCapture`
- `runner_overlay.py`, `launch/sitecustomize.py` (hook chaining; must keep
  frozen runner hooks)
- `native_profile.py` (unwired per-op profiler)
- `scripts/score_dfly2.py`, `scripts/compare_target_traces.py`
- Fork: `vllm/model_executor/layers/fused_moe/experts/rdna2_mxfp4_moe.py`,
  `csrc/rocm/rdna/dsv4/mxfp4_dot2_moe.cu`,
  `csrc/rocm/rdna/dsv4/sparse_mla_decode.cu`,
  `vllm/v1/attention/ops/rocm_rdna2_mla_sparse.py`
- kp: `/opt/deepseek-v41/kernels/kp_v41/{kp_v41_iq,kp_v41_gemv,kp_v41_hotcold,kp_v41_iqcache,kp_v41_attn_replay,kp_v41_compmm}.py`
