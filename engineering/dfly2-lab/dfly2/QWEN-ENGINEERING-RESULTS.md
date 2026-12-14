# Qwen engineering continuation — results, 2026-12-14

Scope: CPU-only continuation of the DFly2 campaign on `inference-host` (gfx1030 / V620,
`kp_v41` lab). No GPU experiments were run in this session; every number below
is either (a) re-extracted from an existing Dec-13/Dec-14 window log, (b) a
CPU test result, or (c) explicitly labelled as inferred. Production was not
touched.

Repository state

- Repo: `/opt/deepseek-v41/lab`, branch `qwen/continuation-20261214`
  (created from `v41/dfly2-probe` HEAD `c7b7469`).
- Preservation commit `a97c883` (138 files, 61,441 insertions) holds the
  prior-session lab artifacts. Large run dirs (`*.pt`, `*.log`) stay local via
  `.gitignore`.
- Modified in this session (uncommitted): `dfly2/iteration_prof.py`,
  `dfly2/test_iteration_prof_cpu.py`, `dfly2/launch/sitecustomize.py`,
  `dfly2/launch/phase2.py`, `dfly2/launch/test_phase2_preflight.py`.
- Note: `launch/phase2.py` pins the lab HEAD in `REVISIONS`
  (`a97c883...`). Committing further changes on this branch re-breaks
  preflight receipts until the pin is updated; receipts record per-file source
  hashes via `checked_inputs()`, so dirty-tree receipts stay valid for the
  exact bytes on disk.

## 1. Instrumentation: target-verification span (P1)

`dfly2/iteration_prof.py` previously instrumented drafter-side spans only
(`propose`, `assemble`, `core`, derived `ctx_rest`). The ~99 ms target
verification figure came from the fork's phase timer (`forward` segment), not
from iteration_prof. This session added a fail-closed `target` span:

- `_KEYS` now includes `target`; `_S` gained `target_installed`.
- Agg entries are `[gpu_sum, host_sum, count, gpu_count]`; `_begin(name,
  events=True)` and `_record()` support capture-skipped host-only spans;
  `_flush()` prints per-key `n=`/`gpu_n=` and divides GPU means by
  `max(gpu_n, 1)` so graph-capture-skipped steps do not dilute GPU averages.
- New `install_target(runner_module=None)` wraps `GPUModelRunner.execute_model`:
  skips `dummy_run`/`is_profile`, records host-only while
  `torch.cuda.is_current_stream_capturing()`, idempotent via a
  `_dfly2_iterprof_target` marker, and raises if the runner module cannot be
  resolved (fail-closed).
- `launch/sitecustomize.py` `OverlayLoader.exec_module` calls
  `iteration_prof.install_target(module)` when `DFLY2_ITER_PROF=1`, after the
  frozen `_HOOKS[RUNNER_NAME]` chain is applied (iqcache/trimcache invariant
  preserved).

Launcher scoping (`launch/phase2.py`): `--iterprof` is accepted only for
`dfly2-*` arms and the native-attention control arms
(`NATIVE_ATTN_ARMS = dfly2-3n/3s/5n/5s/...`); validated fail-closed at the top
of `arm_config`. New matrix arms `dfly2-3n`/`dfly2-3s` (depth-3 native, for a
matched depth comparison against DSpark d3) were added to `MATRIX_ARMS`.

Tests (all CPU, no GPU):

- `dfly2/test_iteration_prof_cpu.py`: 9 tests OK — including fake-runner
  module install, capture-skip host-only recording, idempotence, and flush
  formatting for both span sets.
- `dfly2/launch/test_phase2_preflight.py`: 14 tests OK — including
  `test_iterprof_is_opt_in_and_scoped` and
  `test_matrix_depth3_arms_are_native_eager`.
- Lab-root suite (`/opt/deepseek-v41/venv/bin/python -m pytest`):
  41 pass, 2 skip; the 3 `angelspec` import errors are expected outside the
  dfly2 venv. With `PYTHONPATH=$PWD:/opt/deepseek-v41/AngelSpec` under
  `/opt/deepseek-v41/dfly2-data/venv/bin/python`: 5 pass (`test_draft_core_cpu`,
  `test_slot_correction_cpu`, `test_draft_tp_cpu`).
- `test_runner_overlay_cpu` (3 pass) requires
  `DFLY2_TEST_RUNNER=/opt/deepseek-v41/vllm-rdna/vllm/v1/worker/gpu/model_runner.py`.

Preflight receipts generated (CPU, SHA256 of receipt file):

| Arm | Receipt | SHA256 (first 16) |
|---|---|---|
| dfly2-5s + iterprof | `results/phase2b-qwen-dfly2-5s-iterprof-preflight-20261214.json` | `ec286786a6480649` |
| dfly2-3n | `results/phase2b-qwen-dfly2-3n-iterprof-preflight-20261214.json` | `1e2460a57fe47b80` |
| dfly2-3s | `results/phase2b-qwen-dfly2-3s-iterprof-preflight-20261214.json` | `7fc569445a369e84` |
| dspark3n | `results/phase2b-qwen-dspark3n-iterprof-preflight-20261214.json` | `a06db81840d7d35d` |
| dspark3g | `results/phase2b-qwen-dspark3g-iterprof-preflight-20261214.json` | `ad224326f6663d95` |

These receipts are launch-ready but **no window was launched** (CPU-only
constraint). The next authorized GPU window should run `dfly2-5s --iterprof`
to attribute the target span inside iteration_prof alongside the phase timer.

## 2. Matched matrix and the ~99 ms target verification (P2)

All rows are steady-state (`n=40` flushes, Worker_TP0) from
`/opt/deepseek-v41/kernels/kp_v41/arm0/out/<window>/unit.log`,
plus driver summaries from the same window dirs. "Valid" means measured with
the iqcache/trimcache hook chain restored (post retry27 fix); earlier windows
are marked invalid as production-relative baselines per RUNLOG.

| Arm / window | Mode | C1 ms/step (driver) | C1 tok/s | C2 agg | accept | tok/step | phase forward (GPU) | phase total |
|---|---|---|---|---|---|---|---|---|
| Production DSpark d3 (`:18320` direct, RUNLOG retry26/27) | PIECEWISE | 73.0 | 31.7 | 45.8 | 0.44 | 2.32 | n/a (prod has no phase timer) | n/a |
| Lab dspark3g, retry27 `102345Z` — valid | PIECEWISE | 75.7 | 31.0/32.5 | 46.0 | 0.45 | 2.35 | 57.9 ms @4 rows; 87.6 @8 | 64.1 / 94.8 |
| Lab dspark3n, retry23 `080155Z` — INVALID (no iqcache) | eager | 124.0/120.5 | 18.7/19.4 | 26.0 | 0.44 | 2.33 | 110–116 @4 rows | 117.7–121.9 |
| Lab dfly2-5s, retry30 `120836Z` — valid | eager | 161.2 | 13.5/13.9 | 20.7 | 0.24 | 2.19 | 99.9 @6 rows; 141.9 @12 | 156.0 / 203.4 |
| Lab dfly2-5t, retry31 `124449Z` — valid, instrumented | eager | 165.0 (clean c1b 162.4) | 13.4/13.5 | 20.3 | 0.24 | 2.21 | 97.9–99.2 @6; 142.1 @12 | 156.3–157.6 / 205.1 |

Drafter internals (retry31, `[dfly2-time]`, 1,720 proposals, CUDA events,
instrumentation syncs per proposal — not a clean throughput benchmark):
mtp 2.8–3.1 ms, backbone 25.4 ms, correction 19.2–19.7 ms, head 4.5–5.0 ms,
drafter total 53.7–53.9 ms.

### Why DFly2's target verification (~99 ms) exceeds DSpark's whole iteration (~73–76 ms)

Measured facts, kept separate from inference:

1. **Measured (GPU events):** DFly2 d5 eager verifies 6 rows in
   `forward=97.9–99.2 ms` (`forward@cpu=94.8–97.2`, i.e. host-bound queueing,
   not GPU idle). DSpark d3 graphed verifies 4 rows in `forward=57.9 ms`.
   DSpark d3 eager *without iqcache* verified 4 rows in 110–116 ms — the same
   row count as DFly2's 6-row eager forward is within ~15% of it.
2. **Measured:** graph capture is worth ~50+ ms on the target path in this lab
   (eager-no-iqcache 110–116 ms vs graphed+iqcache 57.9 ms at 4 rows; the two
   effects are not separately decomposed, but retry26/27 isolated iqcache as
   the dominant fix and PIECEWISE was active in both).
3. **Inferred (subtraction, NOT measurement):** RUNLOG's "~111 ms target
   verification" = 165.0 clean driver ms/step − 53.9 drafter total. The direct
   phase-timer measurement of the same quantity is 97.9–99.2 ms GPU (plus
   lm_head 0.8, gather, sample, gap 6.4, prep@cpu 4.1). Use the phase-timer
   figure for kernel work; use 165.0 for end-to-end budget. The ~12 ms delta
   is scheduler/IPC/inter-step overhead outside `execute_model`.
4. **Structural:** DFly2 d5 verifies 6 rows vs DSpark d3's 4 (+50% attention
   rows; sparse-MLA splits drop from 18 to 12 at B=6 per ASTRA §0). At C2 the
   gap widens: 12 vs 8 rows, forward 142.1 vs 87.6 ms (+62%).
5. **Acceptance:** DFly2 live accept is 0.24/slot → 2.19–2.21 tok/step;
   DSpark d3 is 0.44–0.45/slot → 2.32–2.35 tok/step. DFly2 d5 currently yields
   *fewer* tokens per step than DSpark d3 on the live benchmark texts, so its
   extra depth is not paying off end-to-end even before latency.

Conclusion: the ~99 ms figure is dominated by (a) eager execution — DFly2 has
never been run with PIECEWISE capture in a valid iqcache window — and (b) the
6-row verification width. Drafter-side optimisation of the 53.9 ms cannot close
the gap to 75.7 ms/step; the next discriminating GPU experiment is
`dfly2-5s` under PIECEWISE graphs (arm `dfly2-5g` does not exist yet; it needs
a `phase2.py` arm + capture-size check for 6/12-row batches), with
`--iterprof` to attribute the target span.

### Measurement caveats found this session

- **DSpark draft cost is invisible in the phase timer.** In dspark arms the
  `draft` segment reads 0.04 ms and the `dflash_*` marks sum to ~1 ms, yet the
  DFlash speculator runs `_generate_draft` (a full draft-model forward via
  `_run_model`, `spec_decode/dflash/speculator.py:377-405,682`) between the
  `dflash_metadata` mark and `end("draft")` (`model_runner.py:2486→2523`).
  Driver ms/step ≈ phase total in both arms, so the DSpark draft backbone is
  evidently cheap or overlapped, but the phase timer does not attribute it.
  Do not read `draft=0.04ms` as "DSpark has no draft cost"; read it as
  "unattributed". The new iteration_prof `target` span plus a DSpark-side
  equivalent would close this gap in the next instrumented window.
- **lm_head anomaly:** DSpark arms show `lm_head≈5.0–6.0 ms` per step while
  DFly2 arms show `0.8 ms`. Different sampling/logits paths (DSpark computes
  target lm_head eagerly outside a graph; DFly2's head is inside the captured
  region or uses the reduced draft path). Unresolved; flag for the next
  instrumented window.
- **C2 acceptance drop:** retry31 C2a shows tokens/step 1.12 (accept 0.25 per
  request-step but 2 concurrent requests sharing the verify batch) vs C1 2.21.
  Per-request acceptance at C2 is not directly comparable to C1.

## 3. Acceptance re-examination (P3)

Offline probe (Phase 2, CPU fp32 replay of captured traces, `PHASE2-REPORT.md`,
commit `c7b7469`):

| | DSpark live k3 | DFly2 d3 | DFly2 d5 |
|---|---|---|---|
| mean accepted length, short (16 gate prompts) | 3.10 | 3.24 | **4.31** |
| mean accepted length, long (8K/21K) | 2.58 | 2.68 | **3.09** |
| per-pos leading run, short slots 1–5 | 0.77/0.63/0.54 | 0.85/0.74/0.65 | 0.85/0.74/0.65/0.57/0.50 |
| per-pos leading run, long slots 1–5 | 0.78/0.52/0.28 | — | 0.77/0.54/0.37/0.24/0.17 |

Live windows (retry29–31, same engine family, driver benchmark texts):
accept 0.24/slot → 2.19–2.21 tok/step at d5. **The offline probe overstates
live accepted length by roughly 2x** (predicted 4.31 short vs ~2.2 live).
Documented caveats that explain the gap: CPU fp32 replay vs GPU bf16/fp8
kernels; the indexer is recomputed by AngelSpec code rather than the engine's
own top-k picks; stride-2 scoring on short prompts; n=2 long samples; and the
live driver texts (tool-call/format-heavy `multi_decode` + chat) are harder
than the probe's greedy 400-token completions. The close-margin analysis
(`results/phase2b-retry13-close-margin-20261213.json`) shows native vs CPU
head-score margins of ~0.07 with a first divergence at `/mtp_fusion/0/output`
(max_abs 0.0032, bf16 rounding) — i.e. single-slot decisions near ties flip
between replay and live execution.

Implication for depth policy: slots 4–5 carry leading-run 0.57/0.50 (short)
but only 0.24/0.17 (long), and each extra slot adds a verification row
(~+2.8 ms/row per the Phase-2 estimate, more at C2). A fixed depth-5 policy
pays 6-row verification for ~1.2 accepted tokens live. This motivates P4.

## 4. Adaptive depth policy (P4) — implemented as CPU reference + projection

Key discovery: **the fork already ships the production policy.**
`vllm/v1/worker/gpu/spec_decode/adaptive_verification.py` provides
`AdaptiveVerificationManager` (646 lines): per-slot survival probabilities
(`cumprod` of confidences), global slot ranking, cost-table-driven budget
selection (`argmax(estimated_accepted_tokens / cost)`), a triton admission
kernel with per-request prefix semantics, and batch compaction/realloc. It is
gated by `SpeculativeConfig.enable_adaptive_verification` (default False;
`config/speculative.py:633`).

Integration blockers found in source (not config):

- Lab `DFly2Speculator.__init__` (`speculator.py:23-26`) **raises** when
  `enable_adaptive_verification` is set: "DFly2 lab requires eager greedy depth
  3–5 without adaptive verification or watermarking". The DFly2 core is greedy
  vocab-parallel argmax and produces no per-slot confidence probabilities, so
  the manager has no input. Enabling it for DFly2 needs a confidence source
  first (e.g. top1−top2 margin from head logits at each slot), then relaxation
  of that guard.
- `DFly2Speculator.init_cudagraph_manager` (`speculator.py:74-76`) rejects any
  graph mode, so the manager's graph-padded cost tables don't apply to DFly2
  arms until capture lands (P6).
- The DSpark path supports the manager end-to-end today.

Delivered this session (CPU-only):

- `dfly2/adaptive_depth.py` — dependency-free numpy reference transcribing the
  fork's decision semantics: `survival_probabilities`, `select_draft_budget`
  (mirrors `get_num_tokens` scoring), `admit_slots` (mirrors the admission
  kernel's prefix property), `build_cost_tables` (mirrors
  `build_cost_tables_from_curves`, including the `xs > cudagraph_limit`
  exclusion of the limit point from interpolation), `leading_run`, and
  `project_depth_policy`.
- `dfly2/test_adaptive_depth_cpu.py` — **21 tests OK**, including a literal
  fork-oracle transcription cross-checked over 50 randomized cases, prefix
  admission, cost-table step/interp/extrapolation semantics, and trace-policy
  plumbing. Run: `/opt/deepseek-v41/venv/bin/python -m unittest
  test_adaptive_depth_cpu` from `dfly2/`.

Projection on measured acceptance + measured cost (PHASE2-REPORT pooled
conditional per-pos; cost anchored at retry31's measured drafter 53.9 ms and
forward@cpu 94.8 ms @6 rows, ~62.6 ms fixed + ~2.8 ms/row verify):

| Depth | Short E[acc len] | Short tok/ms-eq | Long E[acc len] | Long tok/ms-eq |
|---|---|---|---|---|
| 1 | 1.850 | 16.7 | 1.770 | 16.0 |
| 2 | 2.590 | 22.8 | 2.186 | 19.2 |
| 3 | 3.240 | 27.8 | **2.340** | **20.1** |
| 4 | 3.806 | 31.9 | 2.377 | 19.9 |
| 5 | **4.310** | **35.3** | 2.383 | 19.5 |

- Short text: accepted length grows to 4.31 at depth 5 (reproduces the Phase-2
  probe) and every extra slot pays for itself → depth 5 optimal.
- Long text: survival collapses after slot 3 (0.77/0.42/0.15/0.04/0.006);
  slots 4–5 add +0.04 tokens for +5.6 ms → **depth 3 optimal**; with perfect
  per-slot confidence the budget selector picks 4, i.e. adaptive depth recovers
  ~2.8–5.6 ms/step on long contexts at near-zero acceptance loss.
- Live windows behave like the long profile (accept 0.24/slot → 2.2 tok/step),
  so fixed depth-5 is paying 6-row verification for little on live texts.

Caveats: cost model is estimated, not measured per depth; offline conditional
acceptance overstates live acceptance ~2x (§3), so treat these as relative
depth comparisons, not absolute tok/s predictions. The captured replay traces
in `results/phase2-dfly2-5-*/replay/` cannot be aligned by naive bonus-token ID
matching (IDs recur); trace-level policy evaluation needs the existing
teacher-forced scorer pipeline (`scripts/score_dfly2.py`,
`/opt/deepseek-v41/dfly2-data/scripts/replay_live_cpu.py`) rather than this session's
shortcut.

## 5. Private-TP regression coverage (P5) — expanded, all green

`dfly2/test_draft_tp_cpu.py` grew from 2 to **11 tests (all OK)** under the dfly2
venv + AngelSpec PYTHONPATH (`HIP/ROCR/CUDA_VISIBLE_DEVICES=` empty; the module
never touches a GPU):

- existing: `test_capture_layout_and_read` (bitwise vs `torch_sparse_mla` on
  six captured replay inputs), `test_four_ranks` (barrier-synchronized 4-rank
  shard equivalence, atol 2e-6).
- new `compact_read` edges: fully masked rows produce exactly zero read (sink
  absorbs all softmax mass and is dropped); short-key padding matches the
  explicit zero-padded computation bitwise.
- new `joint_gather`: rank-major `[ff0,a0,ff1,a1,...]` reconstruction verified
  for every rank's local shard view at world=4.
- new `shard_private` error paths: invalid rank (≥world, <0), repeated setup on
  a sharded model, unsupported world size (n_groups=4 with world=3 → "TP must
  own whole attention groups"), unaligned parameter ("unaligned attn_sink"),
  biased projection ("expected bias-free").
- new parameter ownership: shards are fresh clones (`requires_grad=False`);
  zeroing rank 0's `wq_b` leaves rank 1 and the source model bitwise intact.
- new correction semantics: `GatedSlotCorrection` is per-proposal state — two
  fresh instances on the same model produce bitwise-identical steps (no
  cross-proposal leak) and no correction parameter mutates during stepping;
  an all-`-1` index range for a slot runs deterministically through the
  zeroed-read path (`slot_correction.py:72`).

Full CPU suite status after this session:

| Suite | Env | Result |
|---|---|---|
| `test_draft_tp_cpu` + `test_slot_correction_cpu` + `test_draft_core_cpu` | dfly2 venv + AngelSpec | 14 OK |
| `test_adaptive_depth_cpu` + `test_iteration_prof_cpu` | rebase venv | 30 OK |
| `launch/test_phase2_preflight` (run from `launch/`) | rebase venv | 14 OK |
| lab-root suite | rebase venv | 41 pass, 2 skip (3 angelspec import errors expected) |

## 6. Graph-execution boundary candidates (P6) — status

Input is `ASTRA-HANDOVER.md` §1+ and the measurement caveats above. Candidate
boundaries for PIECEWISE capture of the DFly2 path, in order of expected win:

1. **Target verify at 6/12 rows** — the dominant cost (99–142 ms eager). DSpark
   d3 already captures `[1,2,4,8,12,16]`; DFly2 needs 6 and 12 in the capture
   size list and the speculator's `propose` must stay outside the captured
   region (it already is: `end("draft")` closes before output assembly).
   Verified blocker: `DFly2Speculator.init_cudagraph_manager`
   (`speculator.py:74-76`) raises for any mode other than `CUDAGraphMode.NONE`
   ("DFly2 lab does not support target or draft graph replay yet"), and the
   arm guard at `speculator.py:23-26` also requires `enforce_eager`. A
   `dfly2-5g` arm must lift both, starting with target-only capture.
2. **Draft backbone (25.4 ms)** — block-parallel over 6 slots; capture-safe if
   `sparse_kv_indices`/`context_latents` are static buffers (they are, per
   `draft_core.py` forward contract).
3. **Correction loop (19.3 ms, 5 incremental steps)** — data-dependent step
   count is the blocker; a fixed-5 unrolled capture would match retry30's
   bitwise-exact correction.
4. **Head/pick (4.9 ms)** — small; lowest priority.

Boundary rules that must hold: no host sync inside captured regions
(`torch.cuda.is_current_stream_capturing()` guards already exist in
iteration_prof and phase_timer op timing); the frozen runner hook chain stays
applied; capture sizes cover every batch shape the driver emits (4/6/8/12 rows
at C1/C2, plus prefill chunk 4096).

## 7. Exact commands used this session (CPU only)

```bash
# tests
/opt/deepseek-v41/venv/bin/python -m pytest dfly2/test_iteration_prof_cpu.py dfly2/launch/test_phase2_preflight.py -q   # from /opt/deepseek-v41/lab
PYTHONPATH=$PWD:/opt/deepseek-v41/AngelSpec /opt/deepseek-v41/dfly2-data/venv/bin/python -m pytest dfly2/test_draft_core_cpu.py dfly2/test_slot_correction_cpu.py dfly2/test_draft_tp_cpu.py -q
DFLY2_TEST_RUNNER=/opt/deepseek-v41/vllm-rdna/vllm/v1/worker/gpu/model_runner.py /opt/deepseek-v41/venv/bin/python -m pytest dfly2/test_runner_overlay_cpu.py -q

# preflight receipts (no launch)
/opt/deepseek-v41/venv/bin/python dfly2/launch/phase2.py --arm dfly2-5s --iterprof --receipt results/phase2b-qwen-dfly2-5s-iterprof-preflight-20261214.json
# ... same for dfly2-3n, dfly2-3s, dspark3n, dspark3g

# evidence extraction (read-only)
grep -h "PHASE tokens=.* n=40" /opt/deepseek-v41/kernels/kp_v41/arm0/out/<window>/unit.log
grep -h "dfly2-time" /opt/deepseek-v41/kernels/kp_v41/arm0/out/20261214T124449Z/unit.log
```

## 8. Recommended next actions (in order)

1. ~~Implement `dfly2/adaptive_depth.py` + CPU tests~~ — done (§4); the fork's
   `AdaptiveVerificationManager` is the production policy, and the remaining
   work is a DFly2 confidence source (head top1−top2 margin per slot) plus
   relaxing the `speculator.py:23-26` guard.
2. ~~Expand private-TP/slot-correction CPU coverage~~ — done (§5).
3. Add a `dfly2-5g` arm (PIECEWISE + iqcache + slot correction) to
   `phase2.py` with capture-size verification for 6/12 rows; this is the single
   highest-leverage GPU experiment available and directly tests the §2
   conclusion that eager execution is the dominant target-verification cost.
   Blocker to resolve first: `DFly2Speculator.init_cudagraph_manager`
   (`speculator.py:74-76`) rejects any graph mode — the arm needs the lab
   speculator's capture guard lifted or a target-only graph path.
4. Run `dfly2-5s --iterprof` in the next authorized window to attribute the
   target span inside iteration_prof and close the DSpark draft-attribution gap
   (§2 caveats). Preflight receipts are already generated (§1).
5. Re-baseline acceptance on live driver texts before trusting any depth-policy
   projection (§3: offline probe overstates by ~2x); the §4 projection says
   depth 3 is optimal on long/live-like profiles and depth 5 on short.
6. Commit policy: the five modified files plus `adaptive_depth.py`,
   `test_adaptive_depth_cpu.py`, and this document are intentionally left
   uncommitted — committing moves lab HEAD and invalidates the `REVISIONS` pin
   in `launch/phase2.py` until it is updated in the same change (receipts
   record per-file source hashes, so dirty-tree receipts stay valid).