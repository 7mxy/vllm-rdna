# DFly2, kernels and acceptance-fidelity research

DFly2 remains experimental. Production runs DSpark depth 3. The authoritative
final consolidated graph/private-TP results are `dfly2/ASTRA-NEXT.md` on
`experimental/dfly2`; `QWEN-ENGINEERING-RESULTS.md` and `ASTRA-HANDOVER.md` contain
earlier work and must be read with their dates. `ASTRA-RESULTS.md` initially
described CPU qualification; subsequent windows are in `ASTRA-NEXT.md`.

Recovered work covers graph-compatible target verification, generation-scoped
sparse-index provenance, hook chaining, incremental slot correction, private
TP sharding, compact attention, adaptive verification and confidence extraction,
per-request early termination, iteration profiling, CPU regressions, reference
teacher-forced/autoregressive scoring, matched captured-input replay and greedy
verifier-driven anchor simulation. Captured tensors are deliberately excluded.

Latest consolidated measured arms at 34,816 context / OFFLOAD_GB=14:

| Arm | C1 tok/s | C2 aggregate | ms/step | Parity |
|---|---:|---:|---:|---|
| d5 eager | 13.7 | 20.1 | 153–155 | PASS |
| d5 eager + private TP | 14.8 | 21.0 | 147.8 | PASS |
| d5 PIECEWISE + private TP | 18.5 | 20.1 | 117.8 | PASS |
| d3 PIECEWISE + private TP | 21.3 | 31.1 | 97.2 | PASS |
| d5 adaptive admission | 17.6 | 23.2 | unreported | **FAIL**, informational only |

Neither these lab boots nor calculated storage savings qualify 450,560 context.
Private TP's physical KV gain (~0.56 GiB/rank) was subsequently measured;
graph capture cost ~0.83–0.93 GiB available KV. Width-12 graph target verification
remains a measured regression. Per-request early termination is CPU-tested
only and blocked on width-invariant numerical qualification.

Matched-fidelity research found 5/6 proposal vectors equal on six selected
captures; the one reference difference shortened the accepted prefix. A same-row
CPU head control identified an acceptance-sensitive BF16 rounding/tie effect.
This does not establish a workload-wide drafter defect, IQ2 causality or native
GPU-logit equivalence. Raw FP8 cache bytes/scales and native full-vocabulary
logits were absent. Anchor-policy and greedy progression tools preserve actual
accepted-prefix semantics and label overlapping-window sums as hypothetical.
Read the final research report for its current completion state.

The kernel branch also preserves later lab changes beyond deployed frozen
code, including opt-in FP32 dense widening (not bitwise exact), Engram deferred
prefetch and native candidates. Their presence does not enable or qualify them
on `main`. Local working trees and their REVISIONS/PINS are not edited;
published sanitized paths necessarily require new preflights before any lab run.

The newly recovered `QWEN-NEXT-RESULTS.md` adds CPU-tested `dfly2-3gm` /
`dfly2-3gpm` candidates that capture only widths `[4,8]`; their GPU memory
savings remain unmeasured. It identifies an offline 584-byte versus deployed
528-byte global FP8 record-format difference. This is a controlled-substitution
hypothesis, not demonstrated causality for the aggregate acceptance deficit.
The missing raw live cache bytes/scales and workload/index-selection confounds
remain material.
