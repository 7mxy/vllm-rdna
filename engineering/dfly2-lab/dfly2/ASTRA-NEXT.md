# ASTRA-NEXT — DFly2 / DSpark campaign handover (2026-12-14)

Scope: gfx1030 V620 only. Lab evidence from `qwen/continuation-20261214`
(HEAD a97c883 plus uncommitted lab changes). Production was restored and
gated after every window. No permanent deployment.

## Consolidated results (measured today)

C1/C2 are the `window_driver` means; C1 uses `c1b` where present. "target"
is the phase-timer `forward` segment at the stated verification width.
"draft" is the phase `draft` segment. KV is the lab 34,816-token boot
(`Available KV cache memory` / `GPU KV cache size`); production KV is at
450,560. "Parity" is the historical token+logprob gate.

| Configuration | Mode | C1 tok/s | C2 agg | C1 ms/step | accept | tok/step | target C1 | target C2 | draft C1 | KV tokens (lab) | Parity |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Production DSpark d3 | PIECEWISE | **31.7** | **45.8** | 73.0 | 0.44 | 2.32 | 57.9 (4 rows, lab) | 87.6 (8) | ~15-18 (unattributed) | 477,998 @450560 | PASS |
| Lab DSpark d3 (retry27) | PIECEWISE | 31.0/32.5 | 46.0 | 75.7 | 0.45 | 2.35 | 57.9 (4) | 87.6 (8) | n/m | n/m | PASS |
| DFly2 d5 eager (5s) | eager | 13.7 | 20.1 | 153-155 | 0.24 | 2.19 | 96.1-97.5 (6) | 142.1 (12) | 55.7 | 184,046 | PASS |
| DFly2 d5 eager + private TP (5p) | eager | 14.8 | 21.0 | 147.8 | 0.24 | 2.19 | 95.3-95.7 (6) | 150.1 (12) | 46.4 | 253,572 | PASS |
| DFly2 d5 graph (5g) | PIECEWISE | 17.5 | 19.5 | 125.6 | 0.24 | 2.20 | 66.8 (6) | 152.5 (12) | 49.0 | 69,737 | PASS |
| DFly2 d5 graph + private TP (5gp) | PIECEWISE | 18.5 | 20.1 | 117.8 | 0.24 | 2.18 | 68.4 (6) | 157.4 (12) | 37.9 | 138,788 | PASS |
| DFly2 d3 graph (3g) | PIECEWISE | 19.7 | 28.7 | 104.9 | 0.36 | 2.07 | 56-58 (4) | 85-87 (8) | 39.5 | 82,003 | PASS |
| DFly2 d3 eager + private TP (3p) | eager | 14.9 | 27.6 | 139.7 | 0.36 | 2.06 | 94.8-96.0 (4) | 104.3 (8) | 39.3 | 253,334 | PASS |
| **DFly2 d3 graph + private TP (3gp)** | PIECEWISE | **21.3** | **31.1** | **97.2** | 0.36 | 2.08 | 57.7 (4) | 88.0 (8) | **31.3** | **151,080** | **PASS** |
| DFly2 d5 adaptive admission (5a) | PIECEWISE | 17.6* | 23.2* | n/m | n/a | n/a | mixed widths | mixed | n/m | n/m | **FAIL** |
| DFly2 d5 per-request early term | CPU only | — | — | — | — | — | — | — | — | — | 10/10 CPU tests |

\* 5a throughput is informational only: the historical parity gate failed
(token IDs equal, one 8K no-prefix-hit case diverged in logprobs). It must
not be treated as a valid baseline or a deployable arm.

Physical memory findings:
- Private TP is a **measured** physical saving: +0.56 GiB available KV and
  +69,526 tokens at d5 (184,046 -> 253,572), +69,051 at d5 combined
  (69,737 -> 138,788), and +69,077 at d3 combined (82,003 -> 151,080).
  This matches Astra's 582.94 MiB parameter-storage estimate.
- Graph capture costs ~0.83-0.93 GiB of available KV vs the same eager arm
  (5p 253,572 -> 5gp 138,788; 3p 253,334 -> 3gp 151,080). The `device_used`
  point sample shows only ~0.36 GB, so the allocator accounting is not the
  right metric.
- Packed all-gather: 5.95-7.94 calls/proposal, 0.07-0.38 ms GPU each
  (~2.2-2.9 ms/proposal in eager private TP). Communication does not
  outweigh the replicated-computation saving.
- `device_used` steady samples: 3g 32.667 GB, 5g 32.653 GB, 3gp 32.831 GB,
  5gp 32.774 GB, 5p 32.323 GB, 5s 32.294 GB (34,816 ctx, OFFLOAD_GB=14).

## 1. Native exact attention and the twelve-row regression

Measured, not root-caused:
- 6-row graph target 66.8 ms vs 96-97.5 ms eager (-32%).
- 12-row graph target 152-157 ms vs 142.1 ms eager (+7-10%).
- Replay is real (`('replay',6,6):1177`, `('replay',12,12):538`); exact
  real==padded. Both eager and graph use the forced-18 native geometry, so
  **forced splits alone do not explain the graph-vs-eager delta**.
- Forced 18 at 12 rows is 3x the automatic 6-split schedule. Automatic
  geometry: B=4:18, 6:12, 8:9, 12:6, 16:4
  (`sparse_mla_decode.cu:46-55,509-515`; `launch/rdna2_attn_native.py:96-133`).
- Production DSpark width probe (read-only, prompt-mix caveat): C2 44.2,
  C3 39.8, C4 41.3 aggregate; C3 is a local minimum, consistent with a
  shared width/split effect, not a DFly2-only defect.

Next: `ASTRA-ESCALATION-ATTN.md` defines the captured-tensor microbenchmark
(auto vs forced-18, eager vs graph, widths 4/6/8/12/16, kernel/reduction/
workspace/graph overhead separated) and the specific question: can the
18-partition arithmetic be preserved with fewer launches, traffic and
reduction overhead. Also evaluate `dfly2-5g-rm6` (replay disabled >6 rows,
forced-18 kept) as the graph-vs-attention discriminator.

## 2. Native fused DFly2 drafter execution

Measured drafter phases (retry31 d5, CUDA events): mtp 3.0, backbone 25.4,
correction 19.3, head 4.9, total 53.9 ms. In d3 the serial correction/head
shrink with slot count; measured 3g draft 39.5 ms, 3gp 31.3 ms. The backbone
(3 private layers, block-6) is now the dominant drafter item; correction/head
are next. A fused block kernel (MTP + 3 layers + incremental correction +
batched head) is the target. gfx1030 constraints: no MFMA, wave64, 64 KiB
LDS/CU, 16 KiB default per workgroup; M=6 wastes 16x16 tiles, so shape-
specific GEMV/GEMM is required. Reusable: `rdna2_mxfp4_moe.py` (block M=2 for
M=6, packed w13 + fused SwiGLU), `slot_correction.py` (incremental, bitwise
exact), `draft_core.py:64-170`.

## 3. Packed quantised expert execution

Private storage (measured headers): ~3.0486 GiB/rank estimate, ~3.12 GiB
observed; packed experts 1.5820 GiB + scales 0.0989 GiB, attention 0.7075,
correction 0.4983, MTP 0.0977. IQ3/IQ2 expert-only ideal savings 0.3955/
0.7910 GiB before metadata. Existing kernels: `kp_v41_iq.py`,
`kp_v41_hotcold.py`, `kp_v41_iqcache.py`, `kp_v41_gemv.py`,
`rdna2_mxfp4_moe.py:209-311`, `csrc/rocm/rdna/dsv4/mxfp4_dot2_moe.cu`.
Not yet measured on GPU for DFly2. Keep router/attention/norm/MTP at original
precision initially; target remains authoritative.

## 4. Graph memory overhead and 450,560-token recovery

- Production DSpark d3 at 450,560: KV 477,998 (1.06x).
- Graph capture costs ~0.83-0.93 GiB available KV; private TP recovers
  0.56 GiB. Net combined graph+private TP is still ~0.27-0.37 GiB below the
  eager private-TP pool at the same width.
- Recovery plan: staged 59K/128K/200K/320K/450K boots of the combined d3
  arm; require `GPU KV cache size` >= the established 450K reference and
  full historical parity. Levers: capture only widths actually emitted
  (d3 C1/C2 = 4/8; add 12/16 only if C3/C4 are in scope), reduce graph pool
  reservation, private TP (0.56 GiB), then packed IQ3/IQ2 experts.
- Do not lower `max_model_len` 450,560 or claim capacity from a 34,816 boot.

## 5. Standalone captured-tensor reproducers

- Attention: `ASTRA-ESCALATION-ATTN.md` (capture q/kv/indices/sink from one
  decode call; time auto vs forced-18, eager vs graph, widths 4/6/8/12/16;
  bitwise gate against the chunked width-4 reference).
- Drafter: load one `results/phase2-*/replay/draft-*.pt`, instantiate via
  `fork_model.build_fork_core`, time `DFly2Core.forward` under
  `torch.profiler`; `native_profile.install_ranges(model)`.
- Experts: call the packed w13/down kernels directly at M=6 on captured
  latent/keys; compare bitwise to `DraftMoE`, then time.
- Acceptance: reuse `scripts/score_dfly2.py` and
  `scripts/compare_target_traces.py`; do not duplicate the separate Qwen
  acceptance-fidelity investigation.

## 6. Exact locations, bottlenecks, validation

Bottleneck ranking from today's measurements:
1. DFly2 acceptance economics (0.24-0.36/slot; 2.07-2.20 tok/step vs DSpark
   2.32-2.35) — the largest end-to-end gap after target latency.
2. Drafter backbone/correction/head (31.3-55.7 ms phase draft).
3. Target verification width: 57.7 (4 rows) -> 68.4 (6) -> 88.0 (8) ->
   157.4 (12). The 12-row width is the C2 limiter.
4. Graph capture memory (~0.9 GiB) vs private TP (+0.56 GiB).
5. Packed expert execution / IQ quantisation (unmeasured latency).

Key files:
- `draft_core.py:64-190` (block forward, per-request early termination).
- `slot_correction.py` (incremental correction).
- `speculator.py:23-26,74-76,198-205` (graph/private-TP guards, confidence).
- `runner_overlay.py:7-47` (step boundary, PIECEWISE wrapper, replay fail-
  closed publication check).
- `capture.py:160-190` (publication identity/address guard).
- `iteration_prof.py:61-105,250-320` (target/draft/gather spans, replay
  route counts).
- `launch/phase2.py:27-46,116-216` (arms, graph/private-TP env, capture sizes).
- `launch/rdna2_attn_native.py:96-195` (forced-18 exact path).
- `csrc/rocm/rdna/dsv4/sparse_mla_decode.cu:46-55,509-515`.
- `vllm/model_executor/layers/fused_moe/experts/rdna2_mxfp4_moe.py:72-87,209-311`.

Validation commands (CPU):
```
cd /opt/deepseek-v41/lab/dfly2
PYTHONPATH=$PWD:/opt/deepseek-v41/AngelSpec /opt/deepseek-v41/dfly2-data/venv/bin/python -B -m unittest \
  test_early_term_cpu test_draft_core_cpu test_slot_correction_cpu test_draft_tp_cpu -v
cd launch && /opt/deepseek-v41/venv/bin/python -B -m unittest test_phase2_preflight -v
DFLY2_TEST_RUNNER=/opt/deepseek-v41/vllm-rdna/vllm/v1/worker/gpu/model_runner.py \
  /opt/deepseek-v41/venv/bin/python -B -m unittest test_runner_overlay_cpu -v
```
Preflight after any lab edit:
```
/usr/bin/python3 -IB launch/phase2.py <arm> --maxlen 34816 --iterprof --receipt results/<name>.json
```
Production gate after every window: `v41_correctness.py` (sanity 4/4,
deterministic chat, bitwise completion logprobs) and `prefix_probe.py`
(numerical_smoke_gate pass, 12 comparisons, bitwise tokens+logprobs).

## Open items (not completed today)

- `dfly2-5g-rm6` discriminator not run (shutdown before launch).
- Same-prompt DSpark C3/C4 control not repeated; earlier C3/C4 probe is
  prompt-mix-confounded.
- DSpark independent optimisation track: only width scaling probed; no
  target-kernel change measured.
- Acceptance-fidelity: owned by the separate Qwen investigation; do not
  duplicate.
- Early termination: CPU-tested only; host-sync and compaction overhead
  unmeasured; blocked behind the 5a width-invariance parity failure.
