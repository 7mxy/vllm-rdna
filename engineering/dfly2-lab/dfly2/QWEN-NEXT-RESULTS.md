# Qwen engineering continuation — next results, 2026-12-14 (CPU-only session)

Scope: independent CPU-only continuation of the DFly2/DSpark campaign. No GPU
experiments, no production requests or restarts, no sudo, no hardware changes.
All work in the isolated lab clone `/opt/deepseek-v41/lab/dfly2` (branch
`qwen/continuation-20261214`, HEAD `a97c883`, dirty tree recorded per-file in
receipts via `sources`) and the fidelity workspace `/opt/deepseek-v41/fidelity`.

## 1. Executive summary and priorities

1. **Acceptance-fidelity gap is an input-construction problem, now with a
   concrete named suspect.** The offline probe quantizes every context latent in
   the DeepSeek **V4 584-byte** record format; the deployed V4.1 engine stores
   the sparse-pick source cache as **528-byte MXFP8** (all 512 dims e4m3, one
   ue8m0 scale per 32, RoPE dims quantized). A controlled CPU substitution
   experiment is prepared (§2, §6) to quantify this single difference.
2. **Graph memory is not DFly2-specific.** Production DSpark d3 pays the same
   ~0.82 GiB capture cost. The recoverable lever is capture-count reduction:
   new minimal-capture arms `dfly2-3gm` / `dfly2-3gpm` capture only the emitted
   d3 widths {4, 8} instead of the stock [1,2,4,8,12,16] union (§3). CPU-tested.
3. **Best correctness-qualified DFly2 remains `dfly2-3gp`** (C1 21.3 / C2 31.1
   tok/s, KV 151,080). The minimal-capture + private-TP combination
   (`dfly2-3gpm`) is the next GPU-qualification candidate for KV recovery.
4. **Adaptive speculation stays blocked** on the `dfly2-5a` bitwise logprob
   parity failure; early termination remains CPU-tested only (10/10).

## 2. Acceptance fidelity — recovered evidence and new finding

### 2.1 Recovered state (prior session, verified this session)

- `DFLY2-ACCEPTANCE-FIDELITY.md` + artifacts in `/opt/deepseek-v41/fidelity`:
  6 matched live captures → 5 exact proposal agreement between the AngelSpec
  CPU reference and the deployed native path on identical decoded compact
  latents. The single disagreement (anchor 41, `draft-57-full.pt`) makes the
  reference prefix SHORTER (0 vs native 1); earliest boundary that changes it is
  the MoE-1 output splice.
- `correction-controls.json` (6 entries): full-block vs incremental correction
  vs reverse-sparse-order give identical prefixes (0,2,0,4,0,2) → **incremental
  correction is NOT the cause** of any fidelity gap.
- Offline reference emitted-token counts: mean 4.305 over 16 short samples
  (`results/phase2-scores-short.json`, per-sample d5 range 2.34–5.87), 3.089
  pooled long-context (`phase2-scores-long.json`), vs live DFly2 ≈ 2.19–2.21
  tok/step. The gap is NOT explained by GPU arithmetic (matched replay agrees)
  and NOT by incremental correction (controls).

### 2.2 New finding: FP8 record-format mismatch (global segment)

Source-verified this session:

| Path | Global context latents | SWA window latents |
|---|---|---|
| Offline probe (`DSV41TargetReuse.kv_record`, AngelSpec `dsv41_target.py:259-267`) | 584-style: channels 0–447 e4m3, power-of-2 scale per **64**; channels 448–511 kept **bf16** RoPE | same 584-style |
| Deployed compressed cache (sparse-pick source) | **528-byte MXFP8**: all 512 dims e4m3, one ue8m0 scale per **32** (`flashmla_sparse.py:106-113`; `cache_kernels.cu:766` "One UE8M0 byte per 32 elements") | — |
| Deployed SWA cache (`sparse_swa.py:86`, `packed_bytes_per_token=584`) | — | 584-style (matches offline) |

Consequences:

- The offline GLOBAL segment has strictly different quantization noise than the
  deployed drafter reads: rope channels are bf16 offline but e4m3-deployed
  (extra error on 64/512 = 12.5% of channels), while nope granularity is
  coarser offline (group 64 vs 32).
- Scale rule matches (amax-ceil power-of-two: AngelSpec `kv_record`
  `ceil(log2(amax/448))`; engine `fp8_utils.py:133`
  `exp2(ceil(log2(scale_raw)))` with ue8m0), so the difference is purely
  coverage + granularity.
- AngelSpec has **no** 528-format record variant (`_RECORD_NOPE = 448`,
  `_RECORD_GROUP = 64` are the only constants); the offline probe cannot
  currently reproduce the deployed global record faithfully.

This is a candidate contributor to the 4.305-vs-2.2 gap, but it is NOT proven
causal: the live workload text (tool-call/chat driver) and the GPU indexer's
selection path are confounds that CPU substitution cannot fully remove.

### 2.3 Controlled substitution experiment (prepared, queued)

`/opt/deepseek-v41/fidelity/fp8_format_substitution.py` (new this session):

- Modes: `baseline` (584-style everywhere — sanity), `global-528` (window keeps
  584; global re-quantized as deployed 528 MXFP8), `both-528` (upper bound).
- Re-scores the SAME captured continuation and anchors, paired against the
  baseline JSON; reports per-slot flip counts and leading-run means.
- Quantizer dry-run validated: e4m3 round trip on random bf16 latents gives
  mean relative error 2.3%, p99 5.9% (consistent with 3-bit mantissa).
- Run after the in-flight 395-anchor methodology eval completes (§8 commands).

### 2.4 Remaining evidence gaps (unchanged, carried forward)

- Raw FP8 cache bytes/scales were never saved from live captures; reconstruction
  of deployed latents from them is unvalidated.
- Native full-vocabulary logits were never saved; per-slot logit/top-k/margin
  comparisons need the GPU reproducer (§6).
- `DSV4_KP_DRAFT_MOE_REF=1` default may route non-IQ draft experts to reference
  semantics (`kp_v41_iq.py:1376-1380`); an executed-kernel receipt is required
  before attributing any residual to native MXFP4 atomic accumulation.

## 3. Graph memory recovery

### 3.1 Inventory (recovered from window logs, arm names via `forward-env.bin`)

| Arm | Mode | Consumed GiB | Peak-act+graph est | Avail GiB | KV tokens |
|---|---|---|---|---|---|
| dspark5 eager | eager | 26.83 | — | 2.26 | 273,848 |
| dspark3g | graph | 26.83 | 0.82 pool | 1.44 | 172,546 |
| dfly2-5s | eager | 27.59 | 1.62 | 1.51 | 184,046 |
| dfly2-3p | eager+TP | 27.02 | 1.63 | 2.07 | 253,334 |
| dfly2-5p | eager+TP | 27.02 | 1.62 | 2.07 | 253,572 |
| dfly2-3g | graph | 27.59 | 2.45 (pool 0.68/est 0.83) | 0.68 | 82,003 |
| dfly2-5g | graph | 27.59 | 2.55 (pool 0.78/est 0.93) | 0.58 | 69,737 |
| dfly2-3gp | graph+TP | 27.03 | 2.45 (pool 0.70/est 0.83) | 1.24 | 151,080 |
| dfly2-5gp | graph+TP | 27.03 | 2.55 (pool 0.79/est 0.93) | 1.14 | 138,788 |
| **production dspark d3** | graph | — | pool 0.7 / est 0.82 | — | 477,998 (450K ctx) |

Key readings:

- **Graph capture cost is a property of the 40-layer PIECEWISE capture at
  sizes [1,2,4,8,12,16], not of DFly2**: production DSpark pays 0.82 GiB,
  identical to dfly2-3g's estimate.
- Private TP saves 0.56 GiB (drafter parameter sharding) → ~+69K KV tokens.
- The logged "peak activation" for graph arms = transient headroom (~1.62) +
  cudagraph estimate; the eager/dgraph difference is the capture pool only.
- All PIECEWISE/breakable graphs share ONE global pool
  (`cuda_graph.py:199`, `breakable_cudagraph.py:370`); per-size live sets are
  retained for the process lifetime, so pool ≈ Σ over captured sizes.

### 3.2 Capture anatomy (source-verified)

With stock `cudagraph_capture_sizes=[1,2,4,8,12,16]`, d3 spec decode
(`uniform_decode_query_len=4`), the runner captures (~10 graphs):

- decode request graphs from derived sizes {1,2,3,4} × q=4 → 4/8/12/16 tokens;
- prefill token-keyed graphs from the shared list → 1/2/4/8/12/16 tokens.

C1/C2 decode (the production hot path at `max_num_seqs=4`) only ever replays
the 4- and 8-token graphs. Sizes 1/2/12/16 are captured, retained in the pool,
and (for 12/16) rarely replayed under C1/C2-dominant load.

### 3.3 Minimal-capture arms (implemented + CPU-tested this session)

`launch/phase2.py`:

- New arms `dfly2-3gm` (replicated, single-variable control vs `dfly2-3g`) and
  `dfly2-3gpm` (+ private TP, KV-recovery candidate vs `dfly2-3gp`).
- Capture list REPLACED with exactly `[4, 8]` (never unioned). Resolution
  (`vllm/config/vllm.py:2650-2712`, `compilation.py:54-80`) then derives:
  prefill token graphs {4,8}; decode request sizes {1,2} → decode graphs at
  4 and 8 tokens. C1/C2 keep dedicated graphs; ~6 of ~10 captures dropped.
- Expected effect: pool shrinks toward the two hottest sizes; KV recovery
  bounded by (dropped-size live sets). Exact GiB must be measured in the window.
- Documented trade-offs: C3/C4 decode (12/16 rows) and tiny prefills fall back
  to eager piecewise — correctness-preserving (same kernels, fail-closed
  dispatch), latency-relevant only above C2 concurrency. The uncontrolled DSpark
  width probe (C2 44.2 / C3 39.8 / C4 41.3 agg tok/s) suggests ≤C2 is the
  operating point that matters.

### 3.4 Workspace locking (context for any pool-sharing proposal)

`capture_model` locks the workspace after capture "to prevent resizing during
execution. A resize after capture frees the static cuda graph buffer"
(`model_runner.py:1240-1243`, `workspace.py`). Any future cross-shape workspace
sharing must keep that invariant; the minimal-capture arm achieves most of the
saving without touching pool semantics.

## 4. Native kernel matrix status

Carried from the 2026-12-14 Astra campaign (`results/astra-1214-campaign-summary.json`):

- Matched d3/d5 verification-cost matrix complete: `dfly2-3n/3s/5n/5s` (eager,
  native exact attention) + `dspark3n/3g` controls; iterprof receipts per arm.
- Target verification C1 is at parity: dfly2-3g target_c1 57.0 ms vs dspark3g
  57.9 ms. The DFly2 deficit is draft time (39.5 ms at d3) and acceptance
  (0.36 vs 0.44), not target verification.
- Native fixed-split sparse-MLA reduction (width-4 geometry) is wired for all
  matrix arms via `DFLY2_ATTN_NATIVE*` + `kp_attn_ka3.so`.
- `dfly2-5g-rm6` replay-width discriminator ran; MAXROWS=6 receipt recorded.
- No new native-kernel work this session (CPU-only); the kernel matrix needs no
  changes before the minimal-capture qualification.

## 5. CPU regression tests

This session:

- `launch/test_phase2_preflight.py::test_minimal_capture_graph_arms` (new):
  - `-gm`/`-gpm` capture list is exactly `[4, 8]` (replace, not union);
  - LAB=1, slot correction + native attention on; `-gpm` private TP on, `-gm` off;
  - no `--enforce-eager`; speculative depth 3; PIECEWISE mode preserved;
  - contrast: `dfly2-3g` keeps the stock union `[1,2,4,8,12,16]`.
- Full preflight suite re-run after the change: **OK** (all tests).
- Carried forward (unchanged, all green at HEAD): adaptive-depth CPU reference
  (10/10), early-termination per-request masks, slot-correction, forced-width,
  capture/checkpoint/context/reuse-inputs suites.

## 6. GPU reproducers for the parent agent

Prepared CPU-side; execution requires the exclusive GPU window:

1. **FP8 record-format substitution (CPU-first, then GPU confirm)** —
   `fp8_format_substitution.py --mode global-528` on p00 (paired vs the 395-anchor
   baseline). If CPU shows a material acceptance drop, the GPU reproducer is:
   dump live FP8 cache bytes+scales for one capture (the missing evidence in
   §2.4), reconstruct both ways on GPU, and compare draft logits slot-by-slot.
2. **Minimal-capture arm qualification** — `dfly2-3gm` then `dfly2-3gpm` through
   the standard window chain (§8); receipts must record pool GiB, KV tokens,
   C1/C2 throughput, and the bitwise parity gate.
3. **Native logits capture** — extend `gpu_projection_repro.py` to save full
   vocab logits at the disagreement anchor (41) for logit/top-k/margin analysis.

## 7. DSpark optimisation candidates

- Draft-latency reduction is the binding constraint for DFly2 parity: at d3,
  draft 39.5 ms vs target 57.0 ms; DSpark's whole iteration is 73 ms with
  accept 0.44. Breaking even needs draft ≤ ~15–20 ms at equal acceptance, or
  acceptance ≥ ~0.44 at current draft cost (memory: `eager_performance_triage`).
- Private TP already banked: −0.56 GiB, draft 46.4→37.9 ms at d5 (5p→5gp).
- Early termination (per-request survival masking) is CPU-tested; its GPU value
  is bounded by the acceptance distribution — with accept 0.36 at d3 most
  requests already terminate early naturally via the verifier.
- The v620 P2P/HostAR all-reduce work (separate campaign) does not change these
  numbers until qualified; no interaction with the minimal-capture arms.

## 8. Qualification commands (exact, copy-paste)

CPU-only prep (run from `/opt/deepseek-v41/fidelity`):

```bash
# 1. wait for / check the in-flight methodology eval + simulation
#    (bgp_276815f890012U1N5u5eslnJf4; outputs methodology-p00-395.json,
#     simulation-p00.json)

# 2. FP8 format substitution, paired against the baseline:
HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= CUDA_VISIBLE_DEVICES= \
  PYTHONPATH=/opt/deepseek-v41/AngelSpec nice -n 10 \
  /opt/deepseek-v41/dfly2-data/venv/bin/python -B fp8_format_substitution.py \
  --mode global-528 --sample p00.safetensors --dump /opt/deepseek-v41/dfly2-data/samples \
  --anchor-start 14 --anchor-stop 409 --max-anchors 395 --threads 12 \
  --baseline methodology-p00-395.json --out substitution-global528-p00.json

# 3. preflight receipts for the new arms (no launch):
cd /opt/deepseek-v41/lab/dfly2/launch && \
  /opt/deepseek-v41/dfly2-data/venv/bin/python -B -m unittest test_phase2_preflight -v
```

GPU window (parent agent, exclusive lock, production stopped per procedure):

```bash
# minimal-capture d3, replicated control first, then private-TP candidate:
#   arm dfly2-3gm  (vs dfly2-3g baseline: pool GiB, KV tokens, C1/C2, parity)
#   arm dfly2-3gpm (vs dfly2-3gp baseline)
# standard window chain via launch/window_phase2.sh under the lab service;
# receipts land in results/ with per-file source hashes.
```

## 9. Ranked benefits and risks

| # | Action | Expected benefit | Risk | Status |
|---|---|---|---|---|
| 1 | Run `global-528` substitution vs 395-anchor baseline | Names (or clears) the FP8-format suspect for the 4.3→2.2 gap; directs all future fidelity work | None (CPU) | script ready, queued |
| 2 | Qualify `dfly2-3gm` / `dfly2-3gpm` | KV recovery toward 150K–220K tokens at d3; makes long-context DFly2 viable | C3/C4 eager fallback; needs window + parity gate | implemented, CPU-tested |
| 3 | Fix `dfly2-5a` width-invariance parity | Unblocks adaptive/early-termination GPU qualification | BF16 reduction-order sensitivity; may need fixed-width verification | blocked, diagnosed |
| 4 | Save live FP8 bytes + native logits next capture window | Closes §2.4 evidence gaps permanently | window time | procedure ready (§6) |
| 5 | Draft-kernel latency work (d3 ≤ 20 ms) | The actual parity lever vs DSpark | kernel effort, RDNA2 constraints | not started |

## 10. Open questions and Astra assignments

- **Astra A1**: execute §8 GPU commands for `dfly2-3gm` → `dfly2-3gpm` in one
  window (control first), with the bitwise parity gate and pool/KV receipts.
- **Astra A2**: run the substitution experiment (§8 step 2) as soon as the CPU
  box is free; report paired flip counts before/after any GPU work.
- **Astra A3**: extend the dump hook to persist raw FP8 cache bytes/scales and
  native full-vocab logits for one capture (closes §2.4).
- Open: does the 528-vs-584 global-record difference survive contact with the
  GPU indexer's selection path (offline recomputes picks from BF16 hidden; the
  engine picks from FP8-degraded latents)? The substitution isolates KV only;
  a joint substitution needs the A3 artifacts.
- Open: whether pool sharing across mutually exclusive shapes is worth the
  workspace-lock invariant risk, given minimal capture already recovers most of
  the estimate (§3.4).

---
*Generated 2026-12-14 by the CPU-only continuation session. Evidence: source
paths/lines cited inline; campaign data from `results/astra-1214-campaign-summary.json`;
fidelity artifacts in `/opt/deepseek-v41/fidelity`. No GPU state was touched.*