# DFly2 Acceptance Fidelity — Controlled Matched Replay

Date: 2026-12-14. Workspace: `/opt/deepseek-v41/fidelity`.

## Status and interpretation

CPU-only investigation. This work made no changes to production, the trained
backbone architecture, deployed source, target model, released drafter shards
or revision pins. The lab checkout already contains unrelated dirty work and
is not described as a clean historical seal.
No acceptance recovery or production qualification is claimed. No additional
lossy drafter quantisation was introduced. GPU reproduction is not authorised in
the latest scope and was not run.

The six matched captures do **not** show that reference arithmetic improves
acceptance: five proposal vectors agree exactly; the one disagreement makes the
reference accepted prefix **shorter**, not longer. This small, deliberately
selected set cannot explain a workload-wide acceptance deficit or establish
intrinsic drafter quality, IQ2 causality, or a deployed implementation defect.

**The requested CPU investigation is complete**, including the fixed-p00
methodology evaluation and depth-1/3/5 verifier-driven simulation. Native-logit,
raw-FP8 and full provenance questions that cannot be resolved from existing
captures are explicitly escalated below; production fidelity is not certified.
The historical p00 sample is not compared causally to the different retry13
live continuation.

## 1. Scorer repair and validation

`autoregressive_scorer.py` now requires explicit sample basenames and an explicit
half-open anchor range. It validates sample shape, context size (default 2048),
full-depth label availability and anchor count before constructing the model.
There is no file-order-based sample selection.

Repairs:
- Both slot 0 and proposal slot 1 use the anchor as previous token. Proposal
  slot k+1 then uses the prediction from slot k.
- Correctness is `[anchors, depth]`, including batches with more than one anchor.
- First proposal divergence uses the first true mismatch; no divergence is
  represented by JSON `null`, not conflated with a proposal slot.
- Per-slot top-10 IDs/logits, margins, numerical differences and contiguous
  accepted prefixes are reported. Agreement includes the first rejected proposal,
  whose predecessor must still be identical.

The backbone deliberately remains block-parallel: anchor plus five mask tokens,
one six-slot backbone execution, followed by token-conditioned sequential
correction. Re-running the backbone with drafted token embeddings would change
the trained architecture, not repair autoregression. Evidence:
`gitea-lab/dfly2/draft_core.py:104-119,130-177` and AngelSpec
`angelspec/models/dflash.py:2034-2066,2123-2158`.

Tests: `test_autoregressive_scorer.py` and `test_replay_tools.py`: **15 passing**,
including EOS inside an accepted prefix, clipped final bonus, zero acceptance,
missing-tail rejection, explicit selection, shape correctness, and a case where
TF/AR later predictions differ but accepted prefixes agree. One regression
exhaustively checks 3,072 failure-pattern/depth/output-limit/EOS combinations.

Real-model first gate: explicit `p00.safetensors`, T=414, prompt=14,
**anchor [14,15)** only. `short-anchor-14.json`:
- TF and AR accepted draft prefixes both 0; emitted-length convention both 1.
- Logits through the first rejection identical: maximum absolute difference 0.
- First TF/AR proposal difference at slot 2, after the already rejected slot 1.
- All checkpoint tensors loaded, none missing or unused; CPU guard remained active.

Commands (from this workspace):
```bash
HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= CUDA_VISIBLE_DEVICES= \
  /opt/deepseek-v41/dfly2-data/venv/bin/python -B -m unittest \
  test_autoregressive_scorer test_replay_tools -v
HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= CUDA_VISIBLE_DEVICES= \
  PYTHONPATH=/opt/deepseek-v41/AngelSpec \
  /opt/deepseek-v41/dfly2-data/venv/bin/python -B autoregressive_scorer.py \
  --dump /opt/deepseek-v41/dfly2-data/samples --sample p00.safetensors \
  --anchor-start 14 --anchor-stop 15 --threads 8 --out short-anchor-14.json
```

## 2. Exact live replay inputs

Capture directory:
`/opt/deepseek-v41/lab/dfly2/results/phase2-dfly2-5-_ptl3zys/replay`.
Matching request/response:
`/opt/deepseek-v41/kernels/kp_v41/arm0/out/20261213T172720Z/`.

`matched-live-replay.json` records each capture SHA-256, exact targets, positions,
all input shapes/dtypes, source/config hashes and request/response hashes.
`live-input-manifest.json` is the initial standalone inventory.

- Request SHA-256: `4c1138a664882f39ca5918175cc390592c8d9e29f85becebc6332d0a6404d7e0`.
- Response SHA-256: `c71ee4e4159e0db1475859f9b9208e33b2643b535fa2ec8b1af35427c488b4c3`.
- Prompt length 14; labels come from this response, not the earlier p00 response.
- Per-layer compact KV latents `[1,640,512]` BF16; sparse and correction indices
  `[1,6,646]` int32; same arrays are passed to the reference model.
- Normalised target hidden `[1,5120]` BF16 and the same anchor/bonus token.
- Same released packed drafter checkpoint. All four shard hashes verified with
  `sha256sum -c /opt/deepseek-v41/dfly2-data/sha256.actual`: **4/4 OK**.
- Shared embedding and head from the target `kp-dense.safetensors`.
- AngelSpec clean revision `9f11dd0450c44ec5a0a7c18eb35f8a8565fb52ee`.
- Lab checkout HEAD `a97c88319ce9771b69e77cf20d890c67c6d10b70` has pre-existing
  dirty changes. Current source hashes are recorded; HEAD alone is not an exact
  seal of the historical native execution. Capture preflight is retained.

`check_live_authority.py` / `live-authority.json` verify current shared anchor
embeddings equal recorded native MTP input embeddings bitwise for all six, and
the passed normalised hidden equals recorded MTP hidden input for all six.
Independent target final-norm output certifies source-row-zero captures at
anchors 15 and 16. Other selected source rows were not independently recorded.

Transition filenames describe the **previous** verification transition, not
acceptance of the proposals in that file.

## 3. Fresh matched replay result

`controlled_replay.py` directly orchestrates the reference AngelSpec modules;
it does not invoke deployed `DFly2Core` to manufacture the reference chain.
Native proposals and module outputs are immutable captured evidence. Reference
non-expert operations/head use FP32; expert projection computes in FP32 and
returns the configured expert activation dtype. This is not a bitwise GPU emulator.

Accepted prefix excludes the additional target token:

| Capture | Anchor | Native proposals | Reference proposals | Native prefix | Reference prefix |
|---|---:|---|---|---:|---:|
| 47, previous zero | 15 | 41689,8315,5015,11155,271 | same | 0 | 0 |
| 48, previous zero | 16 | 19,16,223,2619,81624 | same | 2 | 2 |
| 49, previous partial | 19 | 50997,2703,201,1536,260 | same | 0 | 0 |
| 51, previous partial | 23 | 201,81624,50997,2703,344 | same | 4 | 4 |
| 57, previous full | 41 | 260,8682,294,4854,50997 | 2689,1840,12187,1137,15 | 1 | 0 |
| 67, previous full | 73 | 15,2619,34169,1878,18586 | same | 2 | 2 |

Agreement: **5/6 full vectors, 25/30 proposal IDs**. Prefixes agree in 5/6.
Native accepted draft total 9, reference 8 on these selected boundaries; this is
not a representative aggregate acceptance estimate. TF/AR accepted prefixes
agree on all six reference replays. Shared wrong proposals in the five agreeing
vectors are prediction errors on these inputs, not recovered by reference
arithmetic; that does not exclude upstream representation issues elsewhere.

At anchor 41 the actual continuation is
`[260,2619,73285,5015,8667]`. Reference slot-one logits are 20.373199 for token
2689 versus 20.299789 for correct token 260 (margin 0.073410). Reference precision
therefore changes an accepted native token into a rejected reference token.

## 4. Boundary comparisons and controlled substitutions

Full per-boundary max-absolute/RMS errors for every capture and correction call
are retained in `matched-live-replay.json`, including norms, MTP, all three
attention/MoE layers, layer outputs and correction. Later correction comparisons
after feedback diverges are not arithmetic-only controls.

Anchor 41 baseline, native BF16 versus reference FP32 (whole six-slot outputs):

| Boundary | Max abs | RMS |
|---|---:|---:|
| MTP fusion | 0.00321221 | 0.000252347 |
| Private attention 0 | 0.0794449 | 0.0110844 |
| Private MoE 0 | 0.547094 | 0.0912573 |
| Private attention 1 | 0.110776 | 0.0231226 |
| Private MoE 1 | 0.192797 | 0.0425458 |
| Private attention 2 | 0.148086 | 0.0314357 |
| Private MoE 2 | 0.294785 | 0.0385854 |
| Hidden correction, first call | 0.215200 | 0.0225205 |

The earliest numerical difference is already MTP fusion; this alone does not
make it consequential. Replacing only the selected recorded native output in
the reference downstream chain gives:

| Native recorded output substituted | Reference prefix at anchor 41 |
|---|---:|
| None (baseline) | 0 |
| MTP fusion | 0 |
| Attention 0 | 0 |
| MoE 0 | 0 |
| Attention 1 | 0 |
| MoE 1 | **1** |
| Attention 2 | 0 |
| MoE 2 | 0 |
| Hidden correction | 0 |
| Baseline projection output rounded to BF16 | 0 |

**MoE-1 output is the earliest tested splice that changes this accepted prefix.**
It includes the effects of native upstream arithmetic and is not proof that
the MoE kernel itself is defective. It recovers the native result in the
reference chain, not a native rejection. Recorded correction substitutions
beyond the first differing token follow the native history, not the reference
history; only common-prefix calls support causal comparison.

Additional correction-only controls, all on identical recorded native backbone
rows and forced native previous-token feedback, are in
`correction-controls.json`: full-block versus incremental correction and sparse
key-order reversal. All six captures / 30 proposal rows completed:
- Full versus incremental correction: **30/30 proposal IDs and 6/6 prefixes
  agree**; worst hidden max-absolute difference `2.3841858e-7`, worst projected
  logit max-absolute difference `6.6757202e-6`.
- Reversing the correction context sparse-key order preserves all 30 proposal
  IDs and all six prefixes; worst hidden max-absolute difference `9.5367432e-7`.
  This is a correction-attention order control, not a test of raw-cache assembly
  or every private-backbone reduction order.
- Attention is included in both correction implementations, but no independent
  native attentive-correction submodule output was captured. Its native
  arithmetic cannot be isolated from the recorded combined correction output.
No private backbone was changed. Harmless differences above were not pursued.

### Same-row vocabulary projection control

`head_cpu_control.py` / `head-cpu-control.json` hold the **recorded native
corrected hidden row and head weights identical**. At anchor 41, slot 1:

| Projection mode | Token 2689 logit | Correct token 260 logit | Selected token | Accepted prefix |
|---|---:|---:|---:|---:|
| CPU FP32 | 20.30129814 | 20.28724289 | 2689 | 0 |
| Same FP32 outputs rounded to BF16 | 20.25 | 20.25 | 260 (lower-ID tie) | 1 |
| Recorded native proposal | not saved | not saved | 260 | 1 |

On these same native rows, BF16 **output rounding alone** reproduces all 30
recorded native proposal IDs, whereas FP32 projection differs at this one slot.
The first slot is a clean comparison with identical predecessor history; later
rows use recorded native feedback and are not a self-fed alternative chain.
This isolates an acceptance-sensitive **projection precision/tie** effect in a
CPU control. It does not prove the unrecorded GPU logits had that exact tie or
emulate GPU GEMM accumulation. It also shows why the MoE-1 splice result alone
must not be called a MoE defect. Actual native logits remain the next escalation.

Important unresolved boundaries:
- Raw FP8 cache bytes/scales were not saved. Identical *decoded compact* latents
  hold cache input fixed in matched replay, but do not validate reconstruction.
- Native full-vocabulary logits were not saved. Reference top-10/logits cannot
  be described as native-logit agreement. Same recorded corrected row versus
  projection arithmetic is the discriminating next boundary.
- Native preflight includes `DSV4_KP_DRAFT_MOE_REF=1`.
  `kp_v41_iq.py:1376-1380` can route non-IQ draft experts to a reference-semantics
  path without FP16 atomics. A fresh executed-kernel receipt is required before
  attributing these saved traces to native MXFP4 atomic accumulation.

## 5. Anchor methodology and live simulation

The fixed historical p00 sample has 14 prompt tokens and 400 captured output
tokens. It is not the retry13 live continuation; the first historical/live token
difference was previously established at output index 15. No subtraction of
their aggregate acceptance is used here.

Original offline methodology selects anchors `range(14,409,2)` (198 independent
windows); all five-label-eligible anchors are `range(14,409)` (395 windows).
Both use the same newly evaluated per-anchor correctness rows when comparing
selection policies, so batching/arithmetic cannot masquerade as selection bias.

`methodology_eval.py` completed all **395 rows** with sample SHA-256
`c4dadb186f89320525e3356f30c5d4f692a6a534206bc1ee2ca6750eb86cbac5`.
An initial small-batch run reached its 40-minute bound without a receipt and is
not evidence. The completed run uses chunk 32, bounded BLAS/OMP threads and atomic
checkpoints; all model tensors loaded with zero missing/unused keys. Changing
computational batching is not a trained-backbone architecture change. The same
computed rows are reused by every selection policy.

`simulate_p00.py` additionally scores
tail anchors 409..412 with their available label depth, checking TF/AR prefix
equivalence, rather than inventing tail acceptance. It compares depths 1,3,5:
- original stride-two selection;
- the common 395-anchor set;
- every full-depth eligible anchor for the selected depth;
- actual greedy verifier-driven progression, with and without EOS stopping.

The simulation counts prefill's first target token separately. Thereafter it
emits contiguous accepted draft tokens plus one additional target token, advances
by that count, and clips at EOS or the 400-token output limit. A clipped final
bonus is not counted as emitted. It records exact visited anchors, per-iteration
draft and target token IDs, emitted IDs, accepted/emitted counts and iteration
counts. Offline sums are labelled hypothetical overlapping-window totals, not
distinct emitted continuation tokens.

### Exact policy comparison, matched `ignore_eos=true`

Mean emitted length means accepted draft prefix + one target token. Simulation
mean excludes the single prefill token: **399 / decode iterations**, not
400 / iterations. Each depth is a cap on sequential correction/proposals from
the same trained six-slot backbone; the backbone is not retrained or resized.

| Fixed depth | Original stride 2, 198 windows | All common 395 windows | Simulated live mean | Decode iterations | Accepted drafts emitted | Target tokens (including prefill) | Total emitted |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1.767677 | 1.754430 | 1.742358 | 229 | 170 | 230 | 400 |
| 3 | 2.691919 | 2.670886 | 2.607843 | 153 | 246 | 154 | 400 |
| 5 | 3.101010 | 3.098734 | 2.912409 | 137 | 262 | 138 | 400 |

All three simulations reproduce exactly the same 400 target continuation IDs.
They count decode iterations separately from the one prefill emission. Including
prefill as a target execution gives 230, 154 and 138 execution steps, respectively.
Accepted-prefix totals over available verifier labels equal emitted accepted
draft totals here; no accepted token was silently counted past the output limit.
The depth-3 final iteration at anchor 412 has only one captured verification
label. The receipt marks this truncation explicitly rather than inventing logits
for the two positions beyond the 400-token capture. Those unobserved positions
cannot change the emitted continuation within the specified output limit.

| Fixed depth | Stride selection effect: original − all 395 | Visited-position effect: simulation − all 395 | Total simulation − original |
|---:|---:|---:|---:|
| 1 | +0.013246 | −0.012072 | −0.025319 |
| 3 | +0.021033 | −0.063043 | −0.084076 |
| 5 | +0.002276 | −0.186325 | −0.188601 |

At depth 5, stride-two sampling itself changes the mean by only **0.002276**.
Verifier-driven visited positions lower it by **0.186325** versus overlapping
anchors, approximately **6.01%** of the overlapping mean. The complete
original-offline-to-simulation change is approximately **6.08%**. These are
controlled *selection/distribution effects on p00 only*, not a quantified
explanation of the different live workload's aggregate deficit.

Offline totals (intentionally overlapping, not a decoded stream):

| Fixed depth | Original accepted-draft sum | Original hypothetical emitted sum | All-395 accepted-draft sum | All-395 hypothetical emitted sum |
|---:|---:|---:|---:|---:|
| 1 | 152 | 350 | 298 | 693 |
| 3 | 335 | 533 | 660 | 1055 |
| 5 | 416 | 614 | 829 | 1224 |

For completeness, using every *full-depth* eligible anchor rather than a common
denominator gives: depth 1 = 399 windows, mean 1.754386; depth 3 = 397 windows,
mean 2.677582; depth 5 = 395 windows, mean 3.098734. These boundary-count differences
are kept separate from the common-395 policy comparison.

### EOS is consequential in this particular captured sample

The target config sets EOS ID **1**, and p00's very first captured output token
at absolute position 14 is **1**. The historical capture deliberately used
`ignore_eos=true`. The primary table faithfully preserves that setting.

With EOS honoured instead, **all three depths emit exactly `[1]`, accept zero
draft tokens, execute zero draft/verifier decode iterations and visit no draft
anchors (`[]`)**. The one token comes from prefill. Reporting a 400-token live
simulation without explicitly retaining `ignore_eos=true` would therefore be
incorrect. This makes p00 unsuitable as a representative ordinary EOS-stopping
workload and is not evidence of a deployed implementation or quantisation defect.

### Exact visited draft anchors (`ignore_eos=true`)

Original independent windows are exactly `list(range(14,409,2))`; all common
eligible windows are exactly `list(range(14,409))`. Below are the complete ordered
live-simulation anchor visits. All emitted target/draft token IDs, per-iteration
accepted counts, additional target IDs and next-anchor positions are retained
in [p00-greedy-simulation.json](p00-greedy-simulation.json), under
`depths.<depth>.simulated_live_ignore_eos.iterations` and `emitted_token_ids`.
The corresponding EOS-honouring lists are empty.

Depth 1 — 229 visits:
<!-- visited-depth1 -->
```json
[14,15,16,18,19,21,23,25,27,28,29,31,32,34,36,37,39,41,43,45,
46,48,50,52,54,56,58,60,62,63,65,66,68,69,70,72,73,75,76,78,
80,82,84,86,88,90,92,94,96,98,100,101,102,103,105,107,109,111,
113,115,117,119,121,123,125,127,128,129,130,132,133,134,136,138,
140,141,143,145,146,148,150,152,154,156,158,160,162,164,166,168,
170,172,174,176,178,179,181,183,185,187,189,190,191,192,194,195,
196,198,200,202,204,205,206,208,210,211,213,215,217,219,221,223,
225,227,229,231,233,235,237,238,240,242,243,245,247,249,250,252,
254,256,257,259,261,263,265,267,269,270,272,274,276,278,280,282,
284,285,287,288,289,290,292,294,296,297,299,301,303,304,306,307,
308,310,312,314,316,317,319,321,322,324,326,327,329,331,333,335,
336,338,339,341,343,345,347,349,351,353,355,357,359,361,362,363,
364,366,368,369,371,373,375,377,379,381,382,383,385,387,389,390,
392,394,396,398,400,402,404,406,408,410,412]
```

Depth 3 — 153 visits:
<!-- visited-depth3 -->
```json
[14,15,16,19,23,27,28,29,33,36,37,41,45,46,48,51,55,56,58,62,
63,66,70,73,75,76,80,84,88,92,96,99,101,102,103,105,109,111,
113,117,119,122,126,127,128,129,130,132,133,134,138,140,141,143,
146,150,154,156,160,164,168,172,176,179,183,185,189,190,191,192,
195,196,200,204,205,206,210,211,213,217,221,225,229,231,235,238,
240,242,243,245,249,250,254,256,257,261,264,268,270,272,274,276,
279,283,284,285,288,289,290,294,297,301,304,306,307,308,312,314,
318,321,322,325,327,329,333,336,338,339,342,346,348,351,355,358,
360,361,362,363,364,368,369,373,375,379,383,387,390,394,397,401,
405,408,412]
```

Depth 5 — 137 visits:
<!-- visited-depth5 -->
```json
[14,15,16,19,25,28,29,34,37,43,46,48,51,56,58,64,67,70,73,75,
76,82,85,87,88,92,96,99,101,102,103,105,109,111,113,117,119,122,
127,128,129,130,132,133,134,140,141,143,146,152,154,156,162,164,
170,174,179,185,190,191,192,195,196,202,204,205,206,210,211,213,
217,221,227,233,235,238,240,242,243,245,250,254,256,257,261,264,
270,272,274,276,279,283,284,285,288,289,290,296,297,303,304,306,
307,308,314,320,321,322,325,327,329,335,336,338,339,342,348,351,
357,359,361,362,363,364,368,369,373,375,381,382,383,387,390,396,
398,404,408]
```

Reproduce the bounded CPU evaluations:
```bash
HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= CUDA_VISIBLE_DEVICES= \
  OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 \
  PYTHONPATH=/opt/deepseek-v41/AngelSpec \
  timeout 2400 /opt/deepseek-v41/dfly2-data/venv/bin/python -B methodology_eval.py \
  --dump /opt/deepseek-v41/dfly2-data/samples --sample p00.safetensors \
  --anchor-start 14 --anchor-stop 409 --max-anchors 395 \
  --threads 8 --chunk 32 --out p00-anchor-policies.json
HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= CUDA_VISIBLE_DEVICES= \
  OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 \
  PYTHONPATH=/opt/deepseek-v41/AngelSpec \
  timeout 1200 /opt/deepseek-v41/dfly2-data/venv/bin/python -B simulate_p00.py \
  --base p00-anchor-policies.json --out p00-greedy-simulation.json --threads 8
```

## 6. Astra escalation package / unresolved evidence

Start with `draft-57-full.pt`, anchor 41, slot 1. Target token 260, native
proposal 260, CPU reference proposal 2689. Preserve the exact capture/request/
response hashes and released checkpoint checksums above.

1. On an authorised isolated GPU window, project the *same recorded native
   corrected hidden row* with the actual vocab-parallel native head. Capture
   local/global FP32 and BF16 logits, tie-breaking and repeated proposal IDs.
   Compare specifically tokens 260 and 2689; do not rerun the whole target first.
2. `gpu_projection_repro.py` provides a bounded single-device head diagnostic,
   with nonblocking acquisition of the established four-GPU lock **before HIP
   import**. It never stops/drains production, and is **not** a TP4 reproducer or
   an executed qualification. Actual TP4 head comparison still requires the
   pinned native environment and all-rank receipts.
3. If head ranking remains unexplained, execute the MoE-1 module on identical
   recorded module inputs in both arithmetic paths. Save routing, accumulation
   dtype, expert IDs, and an executed-kernel marker. The current output-splice
   result does not identify MXFP4 accumulation as the cause.
4. Independently capture raw selected FP8 KV bytes/scales and all selected
   source hidden rows at zero/partial/full transitions. Reconstruct using both
   paths, with identical sparse sets/order, before making a cache-provenance claim.
5. For live anchor-bias quantification on retry13 specifically, obtain all
   target representations along its matching continuation; six snapshots cannot
   supply unvisited anchors. Do not fill them with the historical p00 dump.

Until those missing data exist, implementation-induced rejection explaining
the aggregate deficit is **unresolved**, not established. Historical verifier
parity does not validate drafter arithmetic. No production promotion follows
from this report.

## 7. Final reproducibility/validation gate

`validate_final.py` passes **15 regression tests**, syntax-checks the workspace
Python reproducers without executing GPU code, validates all six live capture
prefix comparisons, all six correction controls, same-row projection controls,
the 395-anchor identity, and all six greedy simulation/EOS cases. It checks that
all 400 emitted IDs (or the single EOS when honoured) are exactly the captured
target continuation. It also parses the visited-anchor lists in this document
and checks them against the machine-readable simulation receipt.

Run CPU-only:
```bash
HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= CUDA_VISIBLE_DEVICES= \
  /opt/deepseek-v41/dfly2-data/venv/bin/python -B validate_final.py
```

`final-validation.json` contains the PASS result and SHA-256 hashes of the report,
source scripts and principal result receipts. `evidence-summary.json` and
`simulation-summary.json` provide compact numerical summaries. No GPU experiment,
production interruption or new lossy quantisation was required to obtain these
CPU results. The missing native logits/raw cache/provenance evidence remains
explicitly unresolved under the latest CPU-only scope, with the narrow Astra
package above rather than a broad audit or a causal claim about quantisation.
