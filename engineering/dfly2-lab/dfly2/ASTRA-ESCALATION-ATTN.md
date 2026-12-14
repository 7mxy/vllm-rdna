# ASTRA ESCALATION — width-dependent sparse-MLA decode (gfx1030)

Status: 2026-12-14. Lab-only, no production approval. This is a focused
native-kernel assignment; the main agent retains GPU ownership.

## Measured evidence

Target-only breakable PIECEWISE DFly2, identical settings except verification
width (`astra-dfly2-5g` window `20261214T154047Z`,
`astra-dfly2-3g` window `20261214T165358Z`, `astra-dfly2-3gp` window
`20261214T200708Z`):

| arm | width | target `forward` | mode | replay count |
|---|---|---|---|---|
| dfly2-3g | 4 | 55.9-58.4 ms | graph | 1231 |
| dfly2-3g | 8 | 85.2-87.3 ms | graph | 563 |
| dfly2-3gp | 4 | 57.7-57.9 ms | graph + private TP | 1225 |
| dfly2-3gp | 8 | 88.0-88.6 ms | graph + private TP | 570 |
| dfly2-5g | 6 | 66.8-69.3 ms | graph | 1177 |
| dfly2-5g | 12 | 152.2-157.0 ms | graph | 538 |
| dfly2-5s | 6 | 96.1-97.5 ms | eager | n/a |
| dfly2-5s | 12 | 142.1 ms | eager (retry31) | n/a |

Replay and exact real==padded shapes are confirmed by
`[dfly2-routes]` in each `unit.log`. The 6-row graph is ~32% faster than
eager; the 12-row graph is ~7-10% **slower** than eager. Production DSpark
also shows a width anomaly at C3: C2 (8 rows) 44.2 aggregate, C3 (12 rows)
39.8, C4 (16 rows) 41.3 (read-only probe, prompt-mix caveat).

**Correction to an earlier assumption:** both eager and graph DFly2 use the
same forced-18 native geometry, so forced splits alone do not explain the
graph-vs-eager regression. The forced-18 path does, however, create 3x the
split partials of the automatic 6-split schedule at 12 rows, so it is a
strong candidate for the *absolute* 12-row cost, not for the graph/eager
delta.

## Source facts

- Split formula: `csrc/rocm/rdna/dsv4/sparse_mla_decode.cu:46-55,509-515`
  `num_splits = max(1, min(32, 288 // (B * (H / HEADS_PER_CTA))))`.
  At H=16: B=4 -> 18, B=6 -> 12, B=8 -> 9, B=12 -> 6, B=16 -> 4
  (`test_phase2_preflight.py:168-171`).
- Lab wrapper: `launch/rdna2_attn_native.py:96-133` forces
  `default_splits(min(B,4),H)=18` for every width to reproduce the historical
  width-4 reduction order. `_check_once` (lines 164-195) proves bitwise
  equality against the chunked width-4 reference.
- kp_attn op signature: `torch.ops.kp_attn.decode(q, swa_k_cache,
  swa_indices, swa_indptr, extra_cache, extra_indices, extra_indptr,
  main_block_size, main_num_rows, extra_block_size, extra_num_rows, scale,
  sink, out, forced_splits)`.
- Replay wrapper: `kp_v41_attn_replay.py` (MAXROWS default 16,
  `DSV4_KP_ATTN_REPLAY_MAXROWS`).

## Required isolated microbenchmark (GPU, guarded)

Capture one real decode attention call's inputs, then time the same call
under the matrix below. Use captured tensors, not random data, for the
numerical comparison; synthetic tensors are acceptable only for timing once
the real-input path is proven.

Capture: a probe modelled on `kp_v41/kp_v41_attnkey_probe.py` that saves
`q`, `swa_k_cache`, `swa_indices`, `swa_indptr`, `kv_cache`,
`topk_indices`, `topk_indptr`, `attn_sink`, `scale` for one layer and one
decode step. Do not save full model activations.

Matrix:
- widths 4, 6, 8, 12, 16 (pad with the last real row exactly as
  `_chunked_into` does; record real vs padded);
- split geometry: automatic `default_splits(B,H)` vs forced 18;
- execution: eager op call vs one CUDA-graph replay of the op;
- repeat each cell >=20 times, report median and p10/p90 after warmup.

Measure separately:
1. main attention kernel time;
2. partial-reduction time (if separable; otherwise derive from a
   `forced_splits=1` control and the workspace size);
3. workspace traffic/bytes (split partials + reduction buffers);
4. graph replay overhead (capture vs replay, node count, stream sync);
5. end-to-end op time at each width.

Numerical gate: for widths <=4 and for the forced-18 path at every width,
compare against the chunked width-4 reference bitwise (uint8 equality, as
`_check_once` does). The automatic-split path is expected to differ; record
the first differing row and max abs.

## Specific unresolved question

Can the historical 18-partition arithmetic be preserved while reducing
physical kernel launches, intermediate memory traffic and reduction overhead
at widths 6-16? Candidate directions to evaluate, not assume:
- fuse the split-partial reduction into the main kernel epilogue while
  keeping the `s=0..17` reduction order;
- a persistent/work-stealing schedule that emits the same 18 ordered
  partitions but fewer CTAs/launches;
- workspace reuse across layers/rows so the partial buffer is not
  reallocated or re-zeroed per call;
- a width-aware split schedule that is proven bitwise-equal to the 18-order
  for the accepted prefix (not merely close).

Do not change the deployable path until the bitwise gate above passes.
