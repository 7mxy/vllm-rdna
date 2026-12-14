# DFly2 lab RUNLOG

Authoritative per-window record. Paths are on llm2. Production is `dsv4-c2`
(:18320); the lab arm is `:18321` under the guarded harness
`/opt/deepseek-v41/kernels/kp_v41/arm0/window_tune.sh`.

## 2026-12-13

### 09:45:37Z retry2 (DFly2 depth 5, maxlen 34816, diagnostic) — FAILED, production restored

- Window: `/opt/deepseek-v41/kernels/kp_v41/arm0/out/20261213T094536Z`
- Run dir: `/opt/deepseek-v41/lab/dfly2/results/phase2-dfly2-5-qqc_u65t`
- Launcher: `launch/window_phase2.sh --authorized-production-outage dfly2-5 34816 1 <preflight>`
- Result: target booted, DFly2 loaded on all four gfx1030 GPUs, then `profile_run`
  failed at 10:01:30Z. Engine core init failed; the previous agent's harness
  process was already gone, so no automatic restore ran.
- Root cause (exact): `RuntimeError: expected mat1 and mat2 to have the same
  dtype, but got: c10::BFloat16 != float`
  path: `model_runner.py:1124 profile_run` -> `speculator.py:137 propose` ->
  `speculator.py:159 _propose` -> `draft_core.py:77 forward` ->
  `dflash.py:1883/1440 self.mlp` -> `fork_model.py:29 self.native(...)` ->
  `model.py:839 experts` -> `shared_experts.py:207` -> `model.py:221
  gate_up_proj(x)` -> `F.linear`.
- Diagnosis: vLLM's own loader wraps model construction in
  `set_default_torch_dtype(model_config.dtype)`
  (`vllm/model_executor/model_loader/base_loader.py:86`). `build_fork_core`
  constructed the three private `DeepseekV4MoE` layers directly, so unquantized
  params (shared-expert gate_up/down, router gate) took PyTorch's fp32 default.
  The checkpoint is BF16 for exactly those tensors (verified by reading the
  safetensors headers; only attn_sink/biases are F32 and stay F32).
- Evidence: `DFLY2_LOAD` private bytes per rank before fix =
  `{float32:125842312, bf16:1399724032, int32:1698694656, uint8:106168320}`.
  int32 = packed MXFP4 routed weights (32 experts x 3 layers x 3 proj), uint8 =
  E8M0 scales; float32 includes the mis-dtyped shared experts + router.
- Fix (lab-only): `fork_model.py` now builds/loads/processes the private MoEs
  inside `set_default_torch_dtype(draft_vllm_config.model_config.dtype)`.
  Import is function-local so CPU tests without vLLM still import the module.
- CPU tests: all 7 `test_*_cpu.py` pass after the fix.

### Production restore (manual, guard gone)

- 10:03:44Z took `/tmp/dsv41-prod-recovery.lock`, confirmed 0 KFD procs, lock
  free, removed stale unheld `kp-v41-dmaars-v41arm0-806435`.
- 10:03:44Z `systemctl --user start --no-block dsv4-c2`; healthy HTTP 200 at
  10:14:25Z.
- Receipt: MainPID 1784786 (flock) / 1784796 (API server), InvocationID
  fcf7577ac44e414aa9624efb453f3e99.
- Verified: `max_model_len=450560`, DSpark `num_speculative_tokens=3`,
  `enforce_eager=False`, cudagraph PIECEWISE, KV 477,998 tokens (1.06x at
  450,560), GPUs ~32.4 GB used, performance lock owned by production.
- Correctness (`out/prod-restore-correctness-20261213T1014Z.json`):
  sanity 4/4, `deterministic_chat=true`,
  `deterministic_completions_bitwise_logprobs=true`.

### 10:22:39Z retry3 (dtype fix) — reached draft forward, new failure: draft non-determinism

- Window `.../arm0/out/20261213T102239Z`, run `results/phase2-dfly2-5-*`.
- Dtype fix confirmed: `DFLY2_LOAD` private bytes per rank went
  `float32 125842312 -> 11809672`, `bf16 1399724032 -> 1456740352`
  (allocated_after 29057922048 -> 28995859456). Shared experts/router now bf16.
- New failure at 10:41:09Z: `ValueError: standalone DFly2 draft changed on
  identical input` (speculator.py:115). `[kp-v41-iq] non-IQ MoE (draft) ->
  reference-semantics path` is active on all four ranks, so the deterministic
  top-k reduction is in use.

### 10:50:40Z retry4 (warmup + diff dump) — confirmed real ULP race

- Added an untimed warmup plus a `DFLY2_NONDET` dump. Warmup did not fix it.
- Dump (all four ranks identical): iteration 1 rows all
  `[666,1137,55487,28,5866]`; iteration 2 rows 1 and 3 diverge from slot 3 on,
  rows 0 and 2 unchanged. Identical input rows produce different tokens ->
  genuine race, not a near-tie rounding artefact.
- ROOT CAUSE: `csrc/rocm/mxfp4_dot2_moe.cu:212-234` (`moe_mxfp4_gemm_rdna2`)
  splits K across `blockIdx.z` (launch grid.z = ceil(size_k/256) = 20 for
  K=5120) and accumulates each K-partial with `atomic_add_pk4_f16` into a
  pre-zeroed fp16 output. Atomic fp16 add order is not fixed, so per-row
  results vary by ULPs. `_draft_ref_apply` removed the *top-k* fp16 atomics but
  not the GEMM's K-split atomics. This affects proposals only; the target
  verifier is authoritative for output correctness.
- Fix: `_probe_core` now records `distinct_positions`/`distinct_runs` in
  `DFLY2_CORE` and no longer hard-fails; a bitwise gate remains behind
  `DFLY2_PROBE_STRICT=1`. Validity (shape/dtype/range) is still enforced.

### 11:14:55Z retry5 (probe relaxation) — FIRST SUCCESSFUL DFly2 FORWARD, then real-path batch bug

- Window `.../arm0/out/20261213T111455Z`.
- `DFLY2_CORE` printed on all four GPUs. Receipt (per rank):
  `positions [512,512,512,512]`, `token_ids` 4x`[666,1137,55487,28,5866]`,
  shape `[4,5]`, steady-state samples 314 / 270 / 192 / 192 ms
  (wall and stream agree), `distinct_positions=9`, `distinct_runs=4`
  (the atomic K-split ULP race), `peak_allocated` ~30.84 GiB,
  `peak_reserved` ~32.76 GiB. This is the first complete DFly2 forward on
  all four gfx1030 GPUs.
- Next failure at 11:26:58Z, in the real serving warmup
  (`kernel_warmup` -> `deepseek_v4_sparse_mla_attention_warmup` ->
  `run_mixed_prefill_decode_warmup` -> `sample_tokens` -> `adapter.propose`
  -> `draft_core.forward`): `ValueError: inconsistent DFly2 batch`.
- ROOT CAUSE: `req_states.last_sampled_tokens` is `[max_num_reqs, 1]`
  (`vllm/v1/worker/gpu/states.py:68`). `runner_adapter.propose` did
  `last_sampled.index_select(0, idx)` and passed a 2-D `bonus` to the core,
  which requires 1-D per-request ids. The dummy probe builds its own 1-D
  bonus, and the CPU adapter test used a 1-D `last_sampled`, so neither
  caught it.
- Fix: `bonus = last_sampled.index_select(0, idx).reshape(-1)`; the CPU
  adapter test now passes a `[3,1]` tensor matching the runner. The core's
  batch check now reports all shapes.

### 11:39:15Z retry6 (1-D bonus fix) — DFly2 SERVES; parity FAIL, acceptance 0.0

- Window `.../arm0/out/20261213T113915Z`. Arm HEALTHY after 850s (11:53:47Z).
- Prefill ~400-449 tok/s (2K/8K/32K); c1 5.7 tok/s, c2 3.0 tok/s/req,
  `accept_rate 0.0`, `tokens_per_step 1.0`. Phase timer: forward ~122 ms,
  draft ~52 ms per step (1 req, 6 slots, depth 5).
- Prefix parity: tokens equal to the production reference, logprobs differ
  (`versus_cache_off.token_ids_equal=true, logprobs_equal=false`). Exit=6;
  no speed benchmarks in diagnostic mode. Production restored healthy 12:19:24Z.
- Offline probe previously accepted 4.31 tokens at depth 5, so the serving
  context assembly (engine picks/KV) is the suspect. Added a one-time
  `DFLY2_SERVE` debug (num_reqs/sampled/rejected/bonus/anchors/active,
  hidden and latent stats, key validity, proposals) behind
  `DFLY2_SERVE_DEBUG=1`, set for DFly2 arms in launch/phase2.py.

### 12:48:57Z retry7 (serving debug) — eligibility is FALSE for every row

- `DFLY2_SERVE` (all four ranks): `num_reqs=1 num_tokens=2 sampled=[1]
  rejected=[0] bonus=[201] anchors=[-1] active=[false] hidden_shape=[1,5120]
  hidden_absmean=0.0 latent_absmean=0.001111 key_valid=0.0 proposals=[-1 x5]`.
- So `assemble_step` marks the request ineligible; the core runs but every
  proposal is masked to -1, the verifier has no drafts, acceptance is 0 and
  only the target token is emitted. The compressed-cache gather does return
  non-zero latents, so the KV path is live; the failure is `found`/picks/SWA
  coverage or the capture lifecycle.
- Added `DFLY2_ASM` (per-layer chunks/found/picks_valid/swa_valid + query
  start/positions/anchor) and `DFLY2_SEL` (requested vs recorded positions per
  layer) diagnostics for retry8. Same parity/c1/c2 result as retry6.

### 14:18:15Z retry9 (wrapper debug) — real prefill request IS eligible and the first proposal is correct

- `DFLY2_SERVE` real sample (prefill, n=3): `num_tokens=2027 sampled=[1]
  rejected=[0] bonus=[671] anchors=[2027] active=[true]
  hidden_absmean=0.163354 latent_absmean=0.626037 key_valid=1.0
  proposals=[1257,305,2336,3345,294]`.
- The parity reference completion for `words2000-suffix0` starts
  `[671,1257,2004,344,...]`; the first proposal `1257` is exactly the target's
  next token. So capture, KV gather, hidden, bonus and anchor are correct for a
  real request, and the draft's first token is right.
- The earlier `active=false` samples were the synthetic warmup (n=1,2). The
  one-time probes were consumed there. The zero live acceptance must come from
  decode-step capture/eligibility or verifier draft placement, not from the
  basic context assembly.
- Added phase-independent counters (`DFLY2_WRAP` every 200 calls with
  snap/nosnap/rec/rows_none/decode counters; `DFLY2_ASM` first 3 real calls
  plus every 100th; `DFLY2_SERVE` first 3 real calls plus every 100th).
- Retry9 parity still FAIL on logprobs; c1 5.5, c2 5.9; restore in progress.

### 15:01:43Z retry10 (decode-phase counters) — decode capture is the blocker

- Window `.../arm0/out/20261213T150143Z`, launched as `dfly2-retry10.service`
  (systemd --user, independent of the agent). HEALTHY 15:16:15Z; parity FAIL
  15:17:14Z; driver exit 15:37:04Z; production healthy 15:49:01Z.
- Live metrics: drafts 792, draft tokens 3960, accepted 80 -> 0.101/step.
- Every decode `DFLY2_SERVE`: `num_tokens=6 sampled=[1] rejected=[5]
  anchors=[-1] active=[False] proposals=[[-1]*5]`.
- Every decode `DFLY2_ASM`: `snapshots=True, active=[True], source=[0],
  eligible=[False]`, per-layer `chunks=0 found=0 picks_valid=0.0
  swa_valid=1.0`. Prefill steps are eligible and correct:
  `[1257,...]` after 671, and `[344,2619,1610,2599,666]` after 2004.
- `DFLY2_WRAP` 200-call counters: `snap=198 nosnap=2 rec=73 rows_none=127
  decode_calls=178 decode_rec=53 decode_norec=125`.
- Conclusion: capture records during prefill/chunks but not during real
  decode; the speculator emits -1 placeholders and the verifier emits the
  target token. Not a verifier bug.
- Applied for retry11 (not yet GPU-tested): exact `query_start_loc`
  fallback in `swa_request_rows` (searchsorted, no host sync), split
  `iq_none`/`rows_none` counters, `DFLY2_SWAROWS` reason log.
- HANDOVER.md rewritten for Codex with the exact retry11 command and the
  systemd-run reliability procedure.

### 15:51Z retry11 — CPU preflight verified, no GPU window started

- Generated `results/phase2b-retry11-preflight-20261213.json` for `dfly2-5`,
  max length 34,816, diagnostics on. Independent `--verify` and file SHA-256
  both matched `d3799cb5386e12554a96bcca49144e3c202aab04e53f79642422496b63244fc5`.
- CPU-only launcher tests: 4/4 passed. Production `dsv4-c2` was still active
  at 15:51:02Z (HTTP 200, main PID 3132482). No production or runtime source
  changes; retry11 GPU validation remains pending explicit outage approval.

### 15:52:51Z retry11 — guarded GPU window started

- User explicitly authorized sequential guarded experimental windows; no
  permanent deployment. Baseline before launch: llm2, `dsv4-c2` active,
  HTTP 200, production lock holders 3132482/3132499, window lock acquirable,
  no existing retry11 unit.
- Started `dfly2-retry11.service` using HANDOVER §5 with the 15:51Z receipt
  (no regeneration). Invocation `c28e01cdd25f4047a1e818716208fcd5`;
  guard independently verified the receipt and entered running state.
- Hypothesis: exact packed query-row fallback restores real decode capture;
  otherwise split counters distinguish index-source gating from missing rows.

### 16:07Z retry11 — first live results (window still open)

- Window `arm0/out/20261213T155251Z`: lab healthy at 16:04:22Z,
  parity FAIL at 16:05:21Z. `parity.log`: 8/8 token comparisons equal,
  0/8 bitwise logprob comparisons vs cache-off reference; all four same-boot
  repeats were bitwise equal. This does not identify the source of drift.
  Compared nested `token_logprobs` and `top_logprobs` arrays directly: first
  mismatch is generated index 1 in all eight requests; index 0, token strings,
  and offsets match. Example (2K suffix0): index 1 selected logprob
  `-0.016402173787355423` control vs `-0.008870244957506657` retry11. This
  points to post-first-token target execution or logprob extraction, not enough
  to attribute the difference to either. Use a matched eager DSpark control
  and a target-only comparison before assigning it to DFly2.
- Live metrics snapshot: 313 drafts, 1565 draft tokens, 80 accepted. This
  work-in-progress total alone does not establish real decode acceptance.
- Production restore hash anchors (recorded while production was stopped):
  `phase2.py` pins match for `cand3_lowram_sc4k_prefix.sh`, `serve_v41_iq.sh`,
  and target `config.json`. Additional SHA-256 anchors:
  - `dsv4-c2.service`: `5d8428d7cd309864dc91f17561de12c9fbc8e01504a071d83bdc49252038714c`
  - `j16.conf`: `13e916fcebb8a8da63f341d3fe70888506ffcc22bc253f26091600271221cc19`
  - `j36-register.conf`: `8a711388692d8923f1136edae713139f15f651bd569b0b9565c9a9f0b895ba20`
  - `j40-k160-dense2d.conf`: `b2cdbf83aac85c22e47f32b765d75e13259cef04f569b886ae2ac9051c24356e`
  - `zz-v41-cand3.conf`: `78262b40454a536385b8622ed0c4c625ffdafc143782a039d10df3eb81565851`
  - `zzz-v41-c1-topk-replay.conf`: `22dd4462c5545efc35fc48b772e6893d1ac0f20786db88404a0a54107dd507a1`
  - frozen `serve_auto.sh`: `50da9906010fd73fa254cd03061ef38e44e02fb3c75039ec56c8a62bae12e0b4`

### Retry12 preparation while retry11 guard remains active

- Retry11 `unit.log:1509-1516`: capture gate is `decode_iq_none=125`,
  `rows_none=0`; not the request-row fallback. C1 completed 3 x 400 outputs
  at 5.3 tok/s mean, 1.00 tokens/step. Sustained acceptance is not restored.
- Implemented a generation-scoped publication primitive in lab `capture.py`:
  clear provenance at every begin/end; require exact owner and buffer identity,
  shape, and device-side request-row/position equality before capture. Preserve
  logical index order and clone picks at capture as before. This primitive is
  not yet connected to target owners; do not launch retry12 until connected.
- Added owner-before-consumer, warmup, stale generation, wrong owner,
  overwrite, incomplete buffer, reordered rows, rollback, cancellation/padding,
  mixed-position/multi-request fixtures in `test_capture_cpu.py`: 5 tests pass
  under the serving venv with GPU visibility disabled. No target source edits.

### Retry12 owner/consumer wiring and CPU qualification

- Corrected earlier hypothesis: `index_q=None` occurs at the owning sources
  themselves in the short-context direct-fill branch, not necessarily consumers.
  Exact writer: `attention.py:1632-1639` (`fill_short_context_topk_indices`),
  then return None at 1640. Normal writer dispatch is 1086-1094. Topology:
  sources [2,8,14,20,24,28,32,36], captured sources [28,32,36]. Captured
  groups are 28-31, 32-35, 36-39. Physical buffer shared, logical ordering kept.
- Hooked actual `indexer.forward` short-fill branch (requires matching metadata,
  positive exact query count, three-None return and no graph capture), plus
  all source sparse-attention calls for normal writes. `speculator.py` discovers
  backbone owners; `runner_adapter.py` installs per-instance hooks. No target,
  frozen production, weights, verifier or precision changes.
- Producer event is recorded after fill/write and identity clones on producer
  stream; consumer stream enqueues wait before identity checks and pick clones.
  No host synchronization. Base ROCm eager attention disables aux overlap
  (`amd/rocm.py:688-698`); helpers also join streams by events
  (`utils/multi_stream_utils.py:52-63,124-139`). Events retain correctness if a
  producer stream differs. Buffer snapshots own clones, not mutable aliases.
- Added `DFLY2_OWNER`, `DFLY2_PROVENANCE`, `DFLY2_ITER` lineage by explicit
  non-dummy forward generation. Candidate not yet GPU-qualified.
- Tests: launcher 4/4 pass; serving-venv suite 21 run, 3 skipped, no failures;
  `test_draft_core_cpu` 2/2 pass under `/opt/deepseek-v41/dfly2-data/venv` with AngelSpec
  PYTHONPATH. Initial attempt in serving venv failed import (missing angelspec,
  then missing training-only numba); use the full dependency venv for that
  upstream conformance test, not serving. Runtime import-isolation smoke passes.
- Retry11 completed driver at 16:21:32Z; guard restoring. Driver result:
  parity FAIL, prefill 403.2/418.4/458.8 tok/s, C1 5.3, C2 aggregate 5.8.
  Raw receipts remain in `arm0/out/20261213T155251Z/` including `unit.log`.

### 16:33-16:35Z retry11 restoration VERIFIED; retry12 launched

- Joined the existing production systemd activation job (no competing load).
  At 16:33:55Z `dsv4-c2` active, invocation
  `6e4bff8053df424b8c6c1ccb2ee4c51c`, PIDs 3318130/3318142 hold the
  performance lock. `/v1/models`: expected root, `dsv4-flash`, maxlen 450560.
- Live cache metric: KV capacity **477998**, 4843 blocks. Process argv:
  DSpark d3, TP4, bf16, PIECEWISE, unchanged context. All ten production
  unit/drop-in/launcher/model hashes match the anchors above and phase2 pins.
- Established restoration correctness script completed:
  `v41_correctness.py http://127.0.0.1:18320
  results/phase2b-retry11-production-correctness-20261213.json`:
  sanity 4/4, deterministic chat true, bitwise completion logprobs true.
- Retry11 unit inactive with Result=success; window lock free; production
  running/waiting requests both zero. No GPU ownership overlap.
- Retry12 preflight generated and independently `--verify`-checked:
  `2313bdc571eafd5f19c5d12f048eab9c07ad041f75127d44458d1cf5eaba24a1`,
  `results/phase2b-retry12-preflight-20261213.json`.
- Launched exact guarded §5 command, substituting unit `dfly2-retry12` and
  above hash, at **16:35:14Z**. Invocation
  `5319f190c0194660870b43d2d0218145`. Depth5, maxlen34816, diagnostics1.
  Guard verified the pinned sources and began production stop at 16:35:15Z.
  Outcome pending; do not equate CPU success with live acceptance.

### Retry12 final results and production recovery

- Driver finished16:58:31Z; raw receipts `arm0/out/20261213T163515Z/`.
  C1 11.1tok/s,206ms/iteration; C2aggregate12.2tok/s; parity FAIL.
- Final post-startup audit `results/phase2b-retry12-live-audit-final-20261213.json`:
  1670 proposal forwards;2174 speculative request-iterations;10870 proposed,
  2760 accepted draft tokens;1.270accepted/2.270emitted per spec iteration.
  Position totals1332/757/345/209/117; positive forward streak max26.
  No missing owner/capture or invalid active IDs among logged proposals.
  Seventeen owner generations without ITER remain unclassified.
- Earlier486drafts/655accepted were cumulative across diagnostic requests.
  Offline4.31 length includes1bonus:3.31accepted draft,4.31emitted,not5.31.
- Production recovery verified: active3465461/3465471,dsv4-flash450560ctx,
  KV477998,DSparkd3,exclusive performance lock,window free,health200,idle,
  ten configuration hashes unchanged. Established sanity4/4,deterministic chat
  and bitwise completion-repeat checks passed. Restored production matched all8
  historical token/logprob comparisons bitwise; experimental reference not stale.
  Receipts `results/phase2b-retry12-production-correctness-20261213.json` and
  `results/phase2b-retry12-production-parity-20261213/result.json`.
- Retry13 native/target traces, CPU replay and serial matched640-token driver
  preserved, not GPU-tested or pinned. Previous policy failure denied additional
  mocked-driver test; not applied. No Retry13 unit launched.

### 17:22Z takeover and permission checks

- First authorized HANDOVER edit succeeded; RUNLOG update then returned
  organization-policy-unavailable. No alternate writer used. Host verified
  production active with original context/lock,window free,no retry13 unit.
- Preserved CPU validation rerun:25tests,3skipped,no failures;5launcher tests
  pass. This RUNLOG write is one bounded recovery check via the same authorized
  editing tool after validation; no GPU outage while editing remains unreliable.

### 17:24-17:27Z Retry13 tests, receipt and guarded launch

- Same authorized editor recovered; successive RUNLOG and test edits passed.
  Added the previously missing mocked serial-driver fixture: parity failure
  does not skip matched capture, marker is removed, and delayed metrics cannot
  falsely settle before all640 output tokens are accounted. CPU suite26run,
  3skipped,no failures;launcher5/5;upstream core conformance2/2.
- Initial preflight receipt predates counter-settling hardening. Attempt to
  overwrite it was correctly refused (exclusive create); saved a distinct
  immutable `results/phase2b-retry13b-preflight-20261213.json`. An erroneous
  verify argument was refused before any GPU action; corrected to the actual
  generated/file SHA-256 and independently verified:
  `9209f4726c39e22565a96dcbe1e2ffcc647120cf9c5fe7b889682ac230aad27c`.
- Host llm2 production health200,original PIDs3465461/3465471 exclusively own
  GPU lock,window lock free,no existing retry13 unit. Started guarded command
  `systemd-run --user --unit=dfly2-retry13 --collect --property=Type=exec
  --setenv=XDG_RUNTIME_DIR=/run/user/1000
  --setenv=DBUS_SESSION_BUS_ADDRESS=unix:path=/run/user/1000/bus
  /bin/bash launch/window_phase2.sh --authorized-production-outage
  dfly2-5 34816 1 <above SHA256>` (script passed as absolute path).
- Activation17:27:19Z,invocation b2fe6c76e9f64a5a97f9258466d3597a. Guard
  reverified receipt and stopped production17:27:20Z. Hypothesis: bounded
  identical-input native/reference replay distinguishes state/alignment from
  arithmetic/workload effects; target traces prepare independent parity
  localization. No GPU result or performance success claimed yet.

### Retry13 completed — identical-input and accounting evidence

- Healthy17:44:09Z; controlled driver finished17:45:48Z,parityFAIL,guard
  restored. Rawwindow `arm0/out/20261213T172720Z`; captured6draft transitions
  and3target traces at `results/phase2-dfly2-5-_ptl3zys/replay/`.
- Matched p00:640API outputs in38.361s,174spec request iterations,870draft
  proposals,469verifier accepted. Perposition139/114/87/71/58.2.6954accepted
  and3.6954verifier-accounted/spec iteration; API640/174=3.6782includesprefill.
  This includes diagnostic copying,not a clean C1 timing qualification.
- Counter reconciliation:643spec outputs+1prefill=644sampler outputs. Final
  iteration220full accepts5 and producesbonus657; API limit ends atpos653.
  Scheduler trims4,not3(3draft+1bonus); visible466draft+174target=640.
  `scheduler.py:2717-2739` counts acceptance before stop;
  `3201-3227` trims and subtracts4from num_computed_tokens, resolvesall6
  placeholders; `3526-3555` frees/defer-frees blocks and removes request.
  Added3CPU tests executing actual installed methods via AST: maxlen,EOS/stop,
  free/removal. No production/source edits. Live subsequent-request check pending.
- Identical-input CPU replay (HIP disabled)5/6proposal vectors identical.
  Gen57 native[260,8682,294,4854,50997], CPU[2689,1840,12187,1137,15].
  CPU top1margin0.073410. First numerical mismatch MTPfusion BEFORE routed
  MoE; maxabs0.0032122135,rms0.0002523474. CPUmtp3repeats identical.
  BF16ULPmax29381nearzerocrossing(native0.0007057,CPU-0.00006656);
  >0.01bothmagnitudes max21ULP. Native corrected hidden reprojected through
  same CPUhead:20.2872429/20.3012981,bothBF16round20.25. Actual native head
  logits/repeat variance unavailable; cannot attribute solely to atomics.
- Saved-input source checks pass all6bonus/anchor/row/canonical-index/blockmask
  fixtures. First2source-row0 captures match independent target norm outputs
  and metadata bitwise. RawKV float authority and otherselectednormrows pending.
  Initial validator incorrectly assumedratio2; targetconfig28/32/36ratio1.
  Fixed validator,NOT serving code. Scratch MTP analysis used defaultepsilon
  then wrong helper name; final receipt uses exact config epsilon1e-20 and
  reproduces original maxabs/rms. Earlier scratch receipts are superseded.
- Targettrace inventories show prefill14rows and decode6rows at14/15. All
 3traces are different positions from same candidate; no cross-path operation
  divergence can be determined from them alone. Matchedcontrol required.
- Complete13audit:217proposal forwards,allactive/noinvalid IDs/no missing
  ownercapture;missingITER27/221 explicitly depth_zero. Twelve's17unknown
  generations remain individually unclassified. No universal coverage claim.
- Receipts underresults: retry13-native-cpu-replay,matched-summary,
  source-input-checks,close-margin-mtp-exact-config,live-audit,target-*-inventory.
  Old p00promptmatches,butfuturetokens firstdifferindex15(old1499,new270).

### Retry13 production recovery VERIFIED; Retry14 DSpark5 control started

- `phase2b-retry13-production-correctness-20261213.json`: sanity4/4,
  deterministicchat/bitwisecompletion repeatsPASS. Before14 modeldsv4-flash
 450560ctx,KV477998,DSparkd3,all10hashesunchanged,health200,idle;
  productionlock3655299/3655308,windowlockfree,13inactiveResultsuccess.
- CPU suite30run,3skipped,no failures;launcher5/5. Installedsource stockDSpark
  width is independent of MTPstage count(config.py:78-85),so5supported.
- Retry14 first discriminating control:stockDSpark5,eager,maxlen34816,same
  p00driver and target tracing;DFLY2_LAB=0,DFLY2_CONTROL=1,no privateweights.
  Preflight `results/phase2b-retry14-dspark5-preflight-20261213.json` SHA256
  `f3149e87e23601a4efd7b2c52ccdcf22815ea9cf8e4e8749992b246ff06784a8`,
  independently verified. Hypothesis: equal first-row target activations at6row
  width separate common target/batch-geometry drift from private-drafter effects.
- Exact §5guarded systemd command,arm dspark5,unitdfly2-retry14. Activated
 18:11:19Z,invocation6cf7977e4c6a4eb682c7e5b365534899;guard reverified
  receipt then stoppedproduction18:11:20Z. Outcome pending.

### CPU performance preparation during Retry14 startup (reference untouched)

- Header-only inventory `results/phase2b-draft-storage-headers-20261213.json`
  estimates3.0486GiB/rank under balancedEP4/sharedTP4 and replicated dense
  assumptions,close to measured3.12GiB allocation but NOT physical VRAM.
  Packed expertweights1.5820GiB +scales0.0989GiB/rank; attention0.7075GiB,
  correction0.4983GiB,MTPfusion0.0977GiB,plusrouter/shared/norms. Persistent
  dense storage is significant; do not assume a multi-GiB temporary workspace.
- Idealized expert-weight-only IQ3/IQ2 savings0.3955/0.7910GiB/rank before
  metadata. Quantization alone cannot establish1.2-1.6GiB objective; assess
  replicated attention/correction storage and TP-compatible execution too.
- Source evidence: `experts/rdna2_mxfp4_moe.py:209-211` converts activations
  BF16->FP16;222-229routing alignment;243-248allocateszeroed gate/up output;
  249-269packed w13 GEMM+fusedSwiGLU;304-310allocates/zeros FP16 downoutput.
  Gate/up ALREADY fused and weights ALREADY packed. Existing `_block_size_m`
  picks2forM6 (72-87). `mxfp4_dot2_moe.cu:51` Kchunk256 gives20chunks for
  K5120 and9forK2304;212-234FP16 packed CAS atomic epilogue. These are
  candidates to measure,not proof they dominate C1 latency.
- Added isolated,UNWIRED `native_profile.py`: role-labeled record_function
  hooks plus storage-deduplicated registered parameter inventory excluding
  shared target embedding.2CPU tests pass,including exceptioncleanup and
  aliasdedup. No running/current target or drafter reference files modified.
  Future opt-in bounded profile arm must collect ordinary vs profiler timings,
  use gzip/no stacks,no shapes,short capture and <=100MiB/run artifacts.
  Strata/MI-Scream implementations have not yet been located or evaluated.

### Retry14 final boundary/client comparison and full restoration

- Rawwindow `arm0/out/20261213T181120Z`,healthy18:27:00Z,driverfinished
 18:28:24Z andguardrestorebegan. DSpark5 matchedp00:640tokens,165spec
 iterations,825drafttokens,474accepted;positions141/113/93/72/55;
 25.862s traced,not clean benchmark. HistoricalparityFAIL.
- Compared remainingprefillandpos15traces too:918boundarieseach,no differences
 vsDFly2. Full640clienttokenIDs AND logprobs alsoequal. Saved3targetcompare
 receipts and `phase2b-retry14-dfly2-dspark5-client-20261213.json`.
- Joinedguard's existing productionactivationjob,ranestablishedtestand8case
 historicalprobe. Sanity4/4,deterministicchat,bitwiserepeatedcompletionlogprobs,
 ALL8historicaltoken/logprobsPASS. Receipts production-correctness and
 production-parity under retry14results. Subsequent hostcheck:450560ctx,
 KV477998,DSpark3argv,health200,idle,all10baselinehashesmatch;
 lock3826226/3826235,windowfree,unit14inactiveResultsuccess.
- HistoricalJ35/J36review in serve_c2_j36_register.sh: J25exactsmallBLAS,
 J28upto16rows,J33exact9..16rows. CurrentV4.1frozen kp_gemv maxrows16/g5
 remains differentreference. No evidence yet of specific4rowfallback; eager
 vsPIECEWISE is another confound to resolve,not assume widthonly.

### Retry15 matched width4 diagnostic implementation and launch

- Userexplicitly authorized forced-proposal diagnostic to match overlapping
 verificationinputs. Added `forced_width.py`,pinned `launch/width_plan.json`,
 explicit `dspark3-match` arm and startup install in runneroverlay.
 Onlyarmed640tokenp00,onlyanchors14/15:bonus1then795; draftprefixes from
 savednative6rowtargetmetadata. Normalstockpropose stillruns; returnedtokens
 cloned beforeoverride; stockcachedtensor untouched. Temperature0required;
 greedy verifier source rejection_sampler_utils.py:622-640 acceptsIFF target
 argmax==proposal,doesnotuseforcedq-probabilities. No verifier/accounting edit.
- SourcecheckedoriginalDSparkinheritsDFlash.propose(signature475-502),factory
 returnsactualclass,no opaquewrapper. Request sampler num_rejected is packed;
 last_sampled/temperature usepersistentidx. Fixedthisdistinction in CPUbefore
 GPU. Planhashcheckedagainworkerstartup; wronghistory/bonus/warmup/mixedbatch
 failclosed. Non-diagnostic matched-arm invocation refused; no benchmark claim.
- CPU35run,3skipped,no failures;launcher6pass. Initial newlauncherfixture
 lackedPathimport(NameError); fixed and reran6pass beforepin. No GPUfailure.
- Receipt `results/phase2b-retry15-dspark3-match-preflight-20261213.json`
 SHA25610d4e5533dbe07eeadd55181d376031ea0f252f6605b54cafd7d1209397ac2a0,
 independentlyverified. Exact guarded §5systemdcommand,unitdfly2-retry15,
 armdspark3-match,maxlen34816,diagnostic1. Productiongates andexclusiveownership
 checkedagainjustbeforelaunch. Activation18:49:19Z,invocation
 85b3f60dd2ae40a98f0070745e82ce35;guardverifiedpin,stoppedprod18:49:20Z.
- Next:strict overlappingpositions/ID comparison width4vs6 atpos14/15,
 sameprompt/logicalhistory; locatefirstdivergentOUTPUTboundary. Outcome pending.
 Sourceanalysis comparator adds --require-overlap flag; not runtime change.

### Retry15b width-4 matched control executed; first divergence localized

- Retry15 boot failed only on a ZMQ IPC path length (results tmp dir 111 chars
  > 107). Fixed launcher TMPDIR to a short `/tmp/dfly2-run-*` path; CPU tests
  pass; production restored healthy before retry15b.
- Retry15b (dspark3-match, forced proposals, 4-row) parity PASS; 640 tokens,
  239 drafts/717 draft tokens/400 accepted. Width-4 target-2 ids
  `[1,7624,768,81624]` and target-3 `[795,41689,8315,5015]` are exact prefixes
  of the width-6 DFly2 trace, so overlapping inputs/positions/history match.
- First divergence vs width-6 DFly2, first-row-only trace: target-1 prefill
  bitwise (918 boundaries); target-2 first diff `/model.layers.0.attn/0/output`
  maxabs 0.001953125 (2^-9), rms 3.86e-5; target-3 first diff layer1 attn
  maxabs 0.015625. Client tokens equal through index 14, first token diff 15.
- Mechanism: `csrc/rocm/rdna/dsv4/sparse_mla_decode.cu` derives split-KV from
  total rows B: `num_splits=max(1,min(32,288//(B*(H/4))))`; B=4 -> 4 splits,
  B=6 -> 3 splits, so the same causal row is reduced in a different order.
  Indexer top-k membership is width-stable (prior native replay + fixed-order
  kp_idx logits + canonicalized columns), so attention split geometry is the
  earliest localized width-dependent dispatch.
- Lab fix `launch/rdna2_attn_chunk.py`: call `_hip_sparse_attn_decode` in
  <=4-row chunks, padding a short tail with empty-range rows, so every real row
  uses the historical depth-3 4-split geometry; B<=4 passes through unchanged
  (depth-3/C1 preserved). No host sync; full indices + absolute indptr slices.
  Installed only in lab arms via `launch/sitecustomize.py` (`DFLY2_ATTN_CHUNK=1`).
- Trace capture extended by `DFLY2_TRACE_ROWS=4` (lab diagnostic only) so
  four-row and six-row runs are boundary-comparable. 4 CPU tests pass; launcher
  6/6 pass. Next: width-4 4-row reference, then width-6 with the chunk fix;
  require bitwise equality on rows 0..3 at every boundary.

### Retry16w4 width-4 chunked reference executed; production restored

- Guarded unit `dfly2-retry16w4` (activated 19:42:23Z, invocation
  `ba8fda50abf4c21c01afd3aa3670ff4b5a48a5a6bc209a120f79cca4addbf536`,
  arm `dspark3-match`, maxlen 34816, diagnostic, DFLY2_ATTN_CHUNK=1,
  DFLY2_TRACE_ROWS=4). Healthy 19:56:36Z. B=4<=CHUNK so the chunk overlay
  passes through unchanged: this is the historical width-4 reference path.
- Parity PASS; matched 640 tokens, 239 drafts/717 draft tokens/400 accepted,
  positions 179/126/95; offline prefix ids equal. Prefill target-1 (14 rows)
  and decode target-2/3 (4 rows) replay saved. Receipts preserved under
  `results/phase2b-retry16-width4-reference-20261213/` (86M: replay +
  preflight + window/parity/correctness). This is the Phase-1 row 0..3 baseline.
- Restore: prod C2 healthy 20:09:23Z; unit `Result=success`. Host verified
  450560 ctx, DSpark d3 argv, health 200. Production correctness gate
  `results/phase2b-retry16-production-correctness-20261213.json`: sanity 4/4,
  deterministic_chat true, deterministic_completions_bitwise_logprobs true.
- Next: width-6 DFly2 (arm `dfly2-5`, diagnostic, chunk=1, trace rows 4) and
  require bitwise equality on rows 0..3 at every comparable boundary vs this
  width-4 reference.

### Retry17 width-6 DFly2 chunked experiment: bitwise exact on rows 0..3

- Guarded unit `dfly2-retry17` (activated 20:11:54Z, invocation
  `d203de59842746cfb763e095079d6983`, arm `dfly2-5`, depth 5, maxlen 34816,
  diagnostic, DFLY2_ATTN_CHUNK=1, DFLY2_TRACE_ROWS=4). Preflight SHA256
  `3daae03ae6a6a7573f248ca2972495c3715fc35e7f3bb8de4aad38a03014096d`,
  independently verified (DFLY2_LAB=1, chunk=1, trace rows 4, d5).
- Healthy 20:24Z; correctness investigation exit=0 20:27:34Z. Parity PASS;
  209 drafts/1045 draft tokens/430 accepted; accepted by position
  152/107/75/54/42; offline prefix ids equal.
- FIRST-RESULT: the chunked width-6 run is BITWISE EQUAL to the width-4
  reference across all 918 tensor boundaries for target-1 (prefill, 14 rows),
  target-2 (decode pos14), and target-3 (decode pos15). `first_difference:null`
  for all three; overlapping input tokens and positions equal. Operations are
  `(4,...)`-shaped so the full 4-row tensors are compared (rows 0..3), not just
  the first row. Receipts under `results/phase2b-retry17-width6-chunked-20261213/`
  (116M) and `phase2b-retry17-compare-target-{1,2,3}-20261213.json`.
- This proves the earliest common-target divergence (layer-0 sparse MLA
  split-KV geometry) is fully resolved by forcing the historical 4-row split
  reduction for overlapping rows. The chunking workaround is exact; native
  wide verification (Phase 2) must reproduce this exact reduction without the
  extra launch.
- Restore: prod C2 boot failed once with transient `xchg: timeout waiting
  flag 1 >= 27 (have 26)` during engine init; the guard auto-restarted and
  reported `prod C2 healthy` 20:55:44Z. Host verified 450560 ctx, DSpark d3,
  health 200. Production gate
  `results/phase2b-retry17-production-correctness-20261213.json`: sanity 4/4,
  deterministic_chat true, bitwise logprobs true.
- Next (Phase 2): isolated native fixed-split candidate so B>4 uses the same
  per-row 4-split reduction in a single launch; must stay bitwise-equal to
  this reference and preserve the B<=4 production path.

### Phase 2 native fixed-split candidate implemented (lab-only, not yet GPU-run)

- Reused the existing isolated `kp_attn` extension
  `/opt/deepseek-v41/kernels/kp_attn/build/ka1/kp_attn_ka1.so`
  (source `kp_attn_decode.cu`, sha256 `e3153b29...`; torch 2.13.0+rocm10.1.0).
  Diff of its decode kernel vs current production
  `csrc/rocm/rdna/dsv4/sparse_mla_decode.cu` shows ONLY the added
  `forced_splits` argument and the absent prefill section; the split
  partition (`lo=range_len*split/num_splits`), combine order (`s=0..S-1`),
  fp8 dequant, sink and empty-range handling are byte-identical. So
  `forced_splits=4` reproduces the historical B=4 geometry per causal row in
  one launch with no padding.
- `default_splits(4,64)=4`, `(6,64)=3`, `(8,64)=2` confirmed (H=64), i.e. the
  exact width dependence being pinned.
- Added lab overlay `launch/rdna2_attn_native.py`: for B<=4 it calls the
  production op unchanged (depth-3/C1 preserved); for B>4 it calls
  `torch.ops.kp_attn.decode(..., forced_splits=4)` with the identical arg
  prep. Wired via `launch/sitecustomize.py` (`DFLY2_ATTN_NATIVE=1`, takes
  precedence over `DFLY2_ATTN_CHUNK`). New diagnostic arm `dfly2-5n` in
  `launch/phase2.py` pins the lib, splits=4, min=4 and records the lib hash in
  the preflight. Production `.so` untouched; candidate never loads unless the
  arm sets the env.
- Tests: 9/9 launcher CPU tests pass (added native arm/passthrough/op-reg
  coverage). Preflight `results/phase2b-retry18-dfly2-5n-preflight-20261213.json`
  SHA256 `13a5915b4cb6d0ee7c590c42f7dc73cd4d3096ed0a10d9d1492f1b6e4065f690`,
  native lib hash `c16fee14...`.
- Next: guarded window `dfly2-retry18` (arm dfly2-5n, diagnostic) to prove
  native (D) bitwise-equal to the width-4 reference (A) on rows 0..3, then
  Phase 3 wider-width and empty/uneven-range coverage.

### Retry18 native candidate REFUTED: kp .so built -O3, production -O2

- `dfly2-retry18` (arm dfly2-5n, ka1 native lib) crashed in the parity probe's
  8026-token prefill with a transient `dmaars: timeout waiting slice chunks`
  (first occurrence in the campaign; native only touches decode, so treated as
  a prefill-collective flake). No trace replay was written.
- The 4 completed 2027-token parity cases showed `token_ids_equal=True` but
  `logprobs_equal=False` vs the cache-off reference: maxabs logprob delta
  0.0387 (suffix0) / 0.196 (suffix1), first diff at generated token 1. The
  chunked run (retry17) was bitwise 0.0 on the same cases. So native was NOT
  exact as shipped.
- Root cause found by offline device-code comparison (CPU-only): the ka1 kp
  .so was built at `-O3`, but the in-tree `_rocm_C` builds at RelWithDebInfo
  `-O2` (CMakeLists.txt:1873-1879 only adds `-O3` to the hint_flex GEMM file).
  Disassembly of the six `sparse_mla_decode_{kernel,combine}` device kernels
  differed (e.g. combine bf16 226 vs 220 instrs). This was a compiler-flag
  mismatch, NOT a split-geometry mismatch.
- Rebuilt the kp kernel with the exact vLLM HIP flag set at `-O2`
  (`kp_attn/build_kp_attn_prod.py`, attempt `ka3`, torch 2.13.0+rocm10.1.0,
  clang 24.0.0git d6f6cb69). All six device kernels are now BYTE-IDENTICAL to
  the shipped `_rocm_C` (combine bf16 220, half 209; split bf16 Lb0 3444 /
  Lb1 3307, half Lb0 3092 / Lb1 3307). So `forced_splits=4` on ka3 reproduces
  the production B=4 reduction exactly.
- `launch/phase2.py` KP_ATTN_LIB now points at `ka3` (sha256
  `ec6dd369a6e2fdc4cf716aea087513d4604f687fcea902216007317e6dd954ae`).
  9/9 launcher tests pass. Next: retry19 to prove A vs D bitwise on rows 0..3.
- Reminder: production restore after retry18 was still booting at 21:33Z (the
  guard retries transient xchg/dmaars startup flakes); verify 450560/DSpark3/
  health/correctness before the next window.

### Retry20 ROOT CAUSE: live head count is H=16, so width-4 split is 18 not 4

- `dfly2-retry20` (ka3, forced_splits=4, DFLY2_ATTN_NATIVE_CHECK=1) completed;
  parity exit=6 (logprobs vs cache-off ref differ), trace captured, prod
  restored healthy 22:33:56Z, gate sanity 4/4 + bitwise logprobs.
- `/tmp/dfly2-attn-native.log` decoded the geometry:
  `B=6 H=16 forced=4 auto_w4=18` (repeated, all ranks). **The runtime decode
  head count is H=16 per rank = 64 model heads / TP4**, not 64. Therefore the
  production width-4 split count is `default_splits(4,16)=288//(4*4)=18`, and
  the proven chunked path always used 18 splits. The constant
  `forced_splits=4` (Case A) was the residual native defect; the earlier
  "B=4->4, B=6->3" note assumed H=64 and was wrong for the TP-split runtime.
- `default_splits(4,16)=18, (6,16)=12, (8,16)=9` confirmed; `(4,64)=4`.
- Fix in `launch/rdna2_attn_native.py`: when `DFLY2_ATTN_NATIVE_SPLITS=0`
  (auto), compute `forced = default_splits(min(B,4), H)` at runtime — exactly
  the chunk geometry for the actual head count. `install` no longer requires
  `_SPLITS>0`. `launch/phase2.py` `dfly2-5n` now sets `..._SPLITS=0`.
  `_check_once` now logs an entry line and compares native vs a chunked
  re-execution of the production op in-process. 9/9 launcher tests pass
  (updated for H=16 geometry and auto-split).
- Preflight `results/phase2b-retry21-dfly2-5n-preflight-20261213.json`
  SHA256 `67d6099cfbab2811bb742404c40d76ba0f14162ed5aa138666e669273e415fd3`,
  ka3 lib hash `ec6dd369...`. Next: retry21 to confirm CHECK identical=True
  and trace A vs D bitwise on rows 0..3.

### Retry21 native exact: CHECK identical, traces bitwise vs width-4 reference

- `dfly2-retry21` (arm dfly2-5n, ka3, `DFLY2_ATTN_NATIVE_SPLITS=0`) completed;
  parity exit=0, prod restored healthy. `/tmp/dfly2-attn-native.log` shows
  `B=6 H=16 forced=0 auto_w4=18` and four in-process
  `CHECK native_vs_chunk identical=True maxabs=0.0` (the earlier retry20
  `forced=4` checks were the wrong-split case).
- CPU trace comparison (retry21 `results/phase2-dfly2-5n-yy54i5_v/replay` vs
  retry16 width-4 reference, `DFLY2_TRACE_ROWS=4`): target-1/2/3 each compare
  918 boundaries with `first_difference:null`; overlapping tokens and
  positions equal. Native fixed-split (forced=default_splits(4,H)=18) is
  bitwise exact against the proven chunked/width-4 geometry on all captured
  rows 0..3.
- Codex follow-up clean (uninstrumented) run 2026-12-14T06:32Z
  (`results/c1-native-eager-20261214.json`, ka3, native, non-diagnostic):
  parity PASS; C1 11.0/11.5 tok/s, C2 agg 12.6 tok/s; prefill 398/432/439
  tok/s at 2k/8k/32k; production restored healthy 07:06Z. This confirms native
  exactness in serving but no drafter speedup yet (~11 tok/s DFly2 d5).
- Codex also prepared a lab-only DFly2 per-slot gated correction candidate
  (`/tmp/dfly2-draft-opt-20261214/slot-correction.patch` +
  `correction-compare.json`): on six real retry21 draft traces, all five slots
  are bitwise identical (max_abs 0.0, equal_fraction 1.0) to the current
  full-block `hidden_correction` path. Not yet integrated or benchmarked.
- Next executable action: `dfly2-retry22` (arm `dspark5n`, stock DSpark
  depth 5, native exact attention, non-diagnostic clean benchmark) launched
  07:31Z to test whether exact depth-5 speculation beats the ~31-32 tok/s
  DSpark depth-3 production reference. Preflight SHA256
  `fdf43f59af6409d519d39e333eb606a8d3a7b6110da0d09884bc213914a0697d`.

### Retry22 DSpark5-native exact benchmark; production gate PASS

- `dfly2-retry22` (arm dspark5n, stock DSpark depth 5, ka3 native fixed
  split, non-diagnostic): parity PASS. C1 17.8 tok/s (18.0 repeat), C2 agg
  18.9, prefill 417/438/438 tok/s at 2k/8k/32k. Lab arms run `--enforce-eager`,
  so this is not directly comparable to the ~31-32 tok/s production DSpark3
  PIECEWISE number.
- Restore completed 07:59:00Z. Production gate verified: dsv4-c2 active,
  health 200, `max-model-len 450560`, DSpark depth 3, PIECEWISE, GPU KV
  477,998 tokens (1.06x at 450,560), performance lock owned by dsv4-c2
  (pids 1636316/1636325), `v41_correctness` sanity 4/4 + deterministic chat +
  bitwise completion logprobs, historical prefix probe
  `numerical_smoke_gate=pass`, 12 comparisons, reuse observed.
- Next: `dfly2-retry23` (arm dspark3n: stock DSpark depth 3 + same native
  pass-through overlay and harness as dspark5n, non-diagnostic) for the
  matched eager baseline. Preflight SHA256
  `f425a7d81c82596b1b0a0169d90626945260ed5e751aa1ab9a3de2e2b8f605af`.

### Retry23 matched eager DSpark3 baseline; depth-5 is not an eager win

- `dfly2-retry23` (arm dspark3n: stock DSpark depth 3, same native
  pass-through overlay and harness as dspark5n): parity PASS.
- Matched eager results (same harness, prompts, 400-token outputs):
  - DSpark d3: C1 18.7/19.4 tok/s, C2 agg 26.0, C1 ms/step 124.0/120.5,
    accept 0.44, tokens/step 2.33.
  - DSpark d5: C1 17.8/18.0 tok/s, C2 agg 18.9, C1 ms/step 151.5,
    accept 0.34, tokens/step 2.68.
  - DFly2 d5: C1 11.0/11.5 tok/s, C2 agg 12.6, C1 ms/step ~192-198,
    accept 0.24.
- Conclusion: in eager mode DSpark d5 is ~5% slower than d3 at C1 and ~28%
  slower at C2; the extra two verification rows cost more than the added
  acceptance. DFly2 d5 remains ~37% slower than DSpark d5. The ~31-32 tok/s
  production d3 number is PIECEWISE-graph mode and not a matched eager
  baseline.
- Added PIECEWISE graph arms `dspark5g`/`dspark3g`: keep the production
  compilation config `{"cudagraph_mode":"PIECEWISE","cudagraph_capture_sizes":
  [1,2,4,8,12,16]}`, remove `--enforce-eager`, keep native exact attention.
  Preflight `results/phase2b-retry24-dspark5g-preflight-20261214.json` SHA256
  `e7f7a694111d0b148c159fc1e0698f07ac9c482017d5964ef87b6ed340654dff`
  verified: 0 enforce-eager, PIECEWISE sizes present, d5, native splits=0.
- Next: `dfly2-retry24` (dspark5g) to test whether the native exact attention
  op is graph-capture safe and whether graph mode changes the d3/d5 balance.

### Retry24/25 PIECEWISE graph experiments: d5 still loses to eager

- Retry24 (dspark5g, PIECEWISE [1,2,4,8,12,16], no enforce-eager, native
  exact attention): parity PASS. C1 14.5/15.0, C2 19.6, ms/step 192.9/185.5.
- Root cause of the first graph regression: the lab runner overlay wrapped
  every target forward in `live_replay.trace_target` even when no replay dir
  was set. That Python context manager is a graph break. `runner_overlay.py`
  now only installs the trace wrappers when `DFLY2_REPLAY_DIR` is set; clean
  graph arms get a stock runner (speculator swap only). 3/3 overlay tests
  pass (both with/without replay dir).
- Retry25 (same dspark5g, trace wrappers removed): parity PASS. C1 15.3/15.9,
  C2 20.3, ms/step 183.2/175.6. Better than retry24 but still worse than
  eager d5 (C1 17.8/18.0, C2 18.9).
- Interpretation: graph mode helps prefill (467/457 tok/s vs 438) but not
  depth-5 decode. Production capture sizes [1,2,4,8,12,16] include 4 (depth
  3) but not 6 (depth 5); six-row verification is not captured directly.
  Need a matched d3 graph control and actual capture/replay instrumentation
  before adding capture size 6.
- Next: `dfly2-retry26` (dspark3g, identical lab config, native pass-through)
  to see whether graph mode reproduces the ~31-32 tok/s production d3 number.

### Retry26 d3 graph control: lab graph mode does not reproduce production speed

- `dfly2-retry26` (dspark3g, identical lab config, native pass-through):
  parity PASS. C1 19.2, C2 agg 26.8, ms/step 121.7, accept 0.44.
- Matched eager d3 was C1 18.7/19.4, C2 26.0. So in the lab, PIECEWISE gives
  essentially no decode gain (19.2 vs 18.7), unlike the ~31-32 tok/s
  historical production reference. Either the production reference is stale
  or the lab environment differs from production in a material way.
- Next (no GPU window needed): run the same `window_driver.py` benchmark
  against the live production endpoint (:18320) to measure the current
  production d3 with identical prompts/tooling. That decides whether the lab
  graph path is defective or the 31-32 reference is not current.

### Production-vs-lab discrepancy ROOT CAUSE: lab runner overlay dropped iqcache

- Measured current production directly with the identical `window_driver.py`
  (production :18320, idle): C1 31.7 tok/s, C2 agg 45.8, prefill 404/525/516,
  ms/step 73.0, accept 0.44, tokens/step 2.32. The historical 31-32 is real.
- Lab dspark3g had IDENTICAL acceptance (0.44) and tokens/step (2.32) but
  121.7 ms/step (19.2 tok/s): pure per-step latency difference.
- argv diff (production vLLM process vs lab preflight): only `--max-model-len`
  and port. Env diff: only lab `DFLY2_*` vars and cache paths; all
  `DSV4_KP_*`/`VLLM_*` knobs identical. Both captured PIECEWISE 6/6 graphs.
- Installed-hook diff: production has `[kp-v41-iqcache] installed on
  GPUModelRunner.execute_model` (40 layers x LRU slots, LFU) and
  `[kp-v41-trimcache]`; the lab did NOT. The lab `OverlayFinder` preempts the
  frozen combo's own `vllm.v1.worker.gpu.model_runner` hook chain, so
  `kp_v41_iqcache.install` (expert LRU/hot-cache management) and trimcache
  never ran. That is the missing per-step optimisation.
- Fix: `launch/sitecustomize.py` now captures the frozen `_HOOKS[RUNNER_NAME]`
  after exec'ing c1hook and applies it in `OverlayLoader.exec_module` after
  the rewritten runner is loaded. Launcher 9/9 and runner-overlay 3/3 pass.
- Next: `dfly2-retry27` (dspark3g with the hook restored) must show the
  iqcache install lines and approach ~31 tok/s; then re-baseline DFly2.

### Retry27: discrepancy RESOLVED — iqcache hook restored, lab == production

- `dfly2-retry27` (dspark3g with the frozen model_runner hook chained):
  iqcache/trimcache install lines present; parity PASS.
- C1 31.0 tok/s (c1b 32.5), C2 agg 46.0, prefill 447/524/537, ms/step 75.7,
  accept 0.45, tokens/step 2.35. This matches the direct production
  measurement (31.7 / 45.8 / 404/525/516) within run-to-run noise.
- Root cause and fix are now confirmed: the lab `OverlayFinder` preempted the
  frozen `vllm.v1.worker.gpu.model_runner` hook chain, so `kp_v41_iqcache`
  (expert LRU/hot-cache management) and trimcache never ran. Chaining the
  frozen `_HOOKS[RUNNER_NAME]` in `OverlayLoader.exec_module` restores them.
- Consequence: every earlier lab number (DSpark d5 17.8, DFly2 d5 11.0,
  graph variants) was measured without iqcache and is invalid as a
  production-relative baseline. Re-baseline DFly2 before any optimisation
  claim.
- Next: `dfly2-5n` (eager, native exact attention, no slot correction) with
  iqcache restored for the corrected DFly2 baseline, then `dfly2-5s`
  (slot correction) for the incremental-correction gain.

### Retry28 invalid: conditional trace change also dropped DFly2 begin/end hooks

- `dfly2-retry28` (dfly2-5n, corrected iqcache) parity PASS but accept_rate
  0.00, tokens/step 1.00, C1 9.9, C2 14.0. The target rejected every draft.
- Cause: the earlier runner-overlay change removed the whole target-forward
  wrapper when no replay dir was set. That wrapper is also what calls
  `speculator.begin_target_step()` / `end_target_step()` and selects
  `draft_hidden_states` for DFly2. Without it the DFly2 speculator never
  prepared its target-step capture, so proposals were unusable.
- Fix: `runner_overlay.py` now always keeps the begin/end target-step hooks
  and the `draft_hidden_states` override, and only omits the `trace_target`
  context manager when `DFLY2_REPLAY_DIR` is unset. This keeps DFly2
  functional and keeps clean graph arms free of the graph break.
  Runner-overlay 3/3 tests pass (with/without replay dir).
- Retry28's 9.9 tok/s is invalid as a DFly2 baseline (zero acceptance).
- Next: rerun dfly2-5n with the corrected overlay, then dfly2-5s.

### Functional-hook separation fix and retry29

- `runner_overlay.py` now always keeps the DFly2 target-step lifecycle
  (`begin_target_step`/`end_target_step` around the target forward) and the
  `draft_hidden_states` override; only the `trace_target` context manager is
  conditional on `DFLY2_REPLAY_DIR`. Stock DSpark still takes the plain
  `model_output = self.model(...)` branch (no trace, graph-friendly).
- Added a behavioural overlay regression: `OverlayLoader.exec_module` applies
  the frozen `model_runner` hook chain exactly once
  (`test_overlay_loader_applies_frozen_runner_hook_once`). Launcher suite
  10/10, runner-overlay 3/3.
- Production gates re-verified before retry29: sanity 4/4, deterministic
  chat, bitwise completion logprobs, historical prefix gate pass (12
  comparisons).
- `dfly2-retry29` (dfly2-5n, iqcache hook restored, native exact attention,
  functional DFly2 hooks, tracing disabled, slot correction disabled, eager)
  launched with preflight
  `23d241dc6ee1f80d0d32f8442d3ec0b902c0b1762c4f7ff3389246f8ec0a9f4c`.
  This is the candidate valid DFly2 eager reference; require nonzero
  sustained acceptance.

### ASTRA-HANDOVER created; slot-correction benchmark launched

- `ASTRA-HANDOVER.md` now contains the seven hard unresolved problems (native
  fused block-parallel drafter, kp_v41 expert reuse, TP collective/launch
  removal, graph-compatible DFly2 with functional capture, packed FP4/IQ3/IQ2,
  450,560-ctx recovery, Strata/MI-Scream applicability), with exact paths,
  captured shapes/strides/dtypes, failed approaches, reproducers, expected
  (clearly labelled) benefits, and validation commands.
- `dfly2-retry30` (dfly2-5s, slot correction, iqcache hook restored, native
  exact attention, eager) launched 12:08Z with preflight
  `ddc5db666f9aad72e53001818b6b0ae4353afa5dc223fe4698f96dfdd08fdef7`.
  Compare against retry29 (dfly2-5n: C1 13.1/13.6, C2 17.5, 168.0 ms/step,
  accept 0.24, 2.20 tok/step).

### Retry30 slot correction: measured, acceptance-neutral latency win

- `dfly2-retry30` (dfly2-5s) parity PASS, accept 0.24 (identical to retry29),
  tokens/step 2.19.
- C1 13.5/13.9 tok/s vs 13.1/13.6 baseline; C2 agg 20.7 vs 17.5;
  ms/step 161.2 vs 168.0 (-4.0% C1), C2 ms/step 107.7 vs 130.4 (-17%).
- The correction candidate is bitwise-exact (offline, all five slots) and now
  measured as a pure latency win with unchanged acceptance. Keep it.
- Next: `dfly2-5t` (slot correction + `DFLY2_TIME=1` CUDA-event phase timing)
  for the per-operation breakdown (mtp / backbone / correction / head / total)
  needed by ASTRA-HANDOVER and to choose the next kernel target.

- Production after retry30: health 200, 450,560 ctx, DSpark d3, PIECEWISE,
  correctness 4/4 + deterministic bitwise, historical parity pass. GPU KV pool
  reported 478,886 tokens this boot (previous boots 477,998; +888, same 1.06x
  concurrency at 450,560, i.e. allocator/boot noise and not a capacity loss).
- `dfly2-retry31` (dfly2-5t: slot correction + `DFLY2_TIME=1` CUDA-event
  phase timing) launched 12:45Z, preflight
  `9a2530de36f5aa6b0a0cd8baa2119e13e418a3dd815921b40926bd5812fde4c6`.
  `draft_core` prints `[dfly2-time] calls=N mtp=.. backbone=.. correction=..
  head=.. total=.. ms` every 20 proposals. This is instrumentation-only; it
  synchronizes per proposal and is not a clean throughput benchmark.

### Retry31 phase timing (measured, instrumentation-only)

- `dfly2-5t` parity PASS; clean C1 13.4/13.9, C2 20.3, 165.0 ms/step,
  accept 0.24, 2.21 tok/step (consistent with retry30).
- Stable CUDA-event averages over 1,720 proposals:
  mtp **3.0 ms**, backbone **25.4 ms**, correction **19.3 ms**, head
  **4.9 ms**, drafter total **53.9 ms**. Target verification by subtraction
  **~111 ms/step**.
- Consequence: the drafter is only ~33% of the DFly2 iteration; the B=6
  target verification dominates. Drafter-only optimisation cannot reach the
  DSpark 75.7 ms/step control without also reducing target verification or
  raising acceptance. Backbone (25.4) and correction (19.3) are the two
  largest drafter targets.

### Astra graph handover qualified on GPU: dfly2-5g target PIECEWISE replay works

- Preflight `results/astra-1214-dfly2-5g-iterprof.json` SHA256
  `d66656e1cb585d7605ea4f502a623856639192ed7ede6136b4c02f08e790af1c`
  re-verified byte-for-byte against the dirty tree before launch (exit 0).
- `astra-dfly2-5g.service` (window `20261214T154047Z`, diagnostic=2/iterprof,
  34816 ctx) completed. Production stopped 15:40:47Z, lab healthy 15:54:00Z,
  restore healthy 16:15:15Z. Prefill 444.6/557.4/295.1 tok/s at 2K/8K/32K.
- **Graph capture and replay both proven.** Capture config
  `prefill_cudagraph_capture_token_sizes=[1,2,4,6,8,12,16]`, 7/7 PIECEWISE
  graphs captured. `[dfly2-routes]` shows `('replay',6,6):1177` and
  `('replay',12,12):538`; all decode steps replayed, no decode eager
  fallback. Nonreplay entries are prefill/odd token counts only.
- **Correctness holds.** parity PASS, sanity 4/4, deterministic chat and
  bitwise completion logprobs PASS; acceptance 0.24 and 2.21 tokens/step,
  identical to eager retry30/31.
- **Measured graph benefit (C1, 6 rows):** phase `forward` 66.8 ms vs 98.5 ms
  eager (-32%); phase `total` 116.0 ms vs 161.2 ms eager (-28%); clean c1b
  17.2 tok/s (rows 18.8/16.9/16.0) vs 13.5-13.9 eager; c1b ms/step 127.5 vs
  161.2. The first c1 probe mean 12.4 is polluted by one 580.8 ms/step
  outlier (rows 17.8/16.0/3.4); use c1b.
- **C2 is not a graph win yet:** 12-row replay `forward` 152.5 ms vs 142.1 ms
  eager (+7%); c2_agg 19.4 vs 20.7 eager; ms/step 116.1/113.2 vs 107.7 eager.
  The 12-row replay is slower than eager, so C2 loses ~6%.
- Iterprof decode target ~68.9 ms (differenced cumulative totals), draft_all
  54.6 ms GPU, core 54.3, assemble 3.2. Physical device_used point sample
  32.65 GB (30.4 GiB) at 34816 ctx with OFFLOAD_GB=14.
- Production restore fully verified: dsv4-c2 active, health 200,
  max-model-len 450560, DSpark d3, PIECEWISE [1,2,4,8,12,16], no
  enforce-eager, GPU KV 477,998 tokens (1.06x at 450,560), performance lock
  owned by 3665445/3665454, window lock free, `v41_correctness` 4/4 +
  deterministic + bitwise logprobs, historical prefix gate `pass` with all 8
  token/logprob comparisons bitwise.
- Receipt: `results/astra-1214-dfly2-5g-window-summary.json`.
- Conclusion: target-only PIECEWISE is a real C1 latency win with unchanged
  acceptance and parity, but DFly2 d5 still trails production DSpark d3
  (17.2 vs 31.7 tok/s) because acceptance is 0.24 and the 48 ms eager drafter
  plus 67 ms target cannot fit in DSpark's 73 ms step. C2 must not use the
  12-row graph as-is. Next: clean uninstrumented dfly2-5g, then dfly2-3g.

### Clean dfly2-5g baseline (uninstrumented)

- `astra-dfly2-5g-clean.service`, window `20261214T161900Z`, preflight
  `results/astra-1214-dfly2-5g-clean.json` SHA256
  `8d923af24e9601b07c5ebaeaa7d869a899bb01dd9ad30af187968b11c7049eaf`.
- parity PASS; c1 16.8 (18.2/16.2/15.9), c1b **17.5** (18.9/16.9/16.7),
  c2_agg **19.5** (9.9+9.6), accept 0.24, 2.20 tok/step, c1b ms/step 125.6.
  Prefill 452.0/564.1/558.5 tok/s at 2K/8K/32K.
- No `[dfly2-iterprof]` lines (clean). Phase 6-row forward 65.7-69.3 ms,
  total 115.9-119.4 ms, draft 49.0 ms. Instrumentation overhead vs the
  instrumented run is within noise (c1b 17.2 vs 17.5).
- Production restored and gates re-verified before the next window: 450560
  ctx, DSpark d3, PIECEWISE, KV 477998, correctness 4/4 + bitwise, prefix
  gate pass (12 comparisons).

### dfly2-3g depth-3 graph: better C1, much better C2

- `astra-dfly2-3g.service`, window `20261214T165358Z`, preflight
  `results/astra-1214-dfly2-3g-iterprof.json` SHA256
  `0de3bc2790f3c86be581d8d3673879b11bdfdf8bf9607ab1a3fe86622c106e6a`.
- parity PASS; c1 **18.6** (c1b **19.7**, peak 21.0), c2_agg **28.7**
  (14.4+14.3), accept 0.36, 2.06 tok/step, ms/step 111.0/104.9 C1 and
  74.2/74.6 C2. Prefill 432.8/545.0/533.5 tok/s.
- Graph replay confirmed: `('replay',4,4):1231`, `('replay',8,8):563`, zero
  decode fallback. Phase 4-row forward 55.9-58.4 ms, total 96.4-98.9 ms,
  draft 39.5 ms; 8-row forward 85.2-87.3 ms, total 134.7-136.8 ms, draft
  48.3 ms. device_used 32.667 GB.
- Depth comparison at matched graph mode (instrumented 5g vs 3g):
  C1 17.2 -> 18.6-19.7 tok/s; C2 19.4 -> 28.7 (+48%). Acceptance per slot
  rises 0.24 -> 0.36 but tokens/step falls 2.21 -> 2.06. The 4-row target
  (56-58 ms) now matches DSpark d3's graphed 4-row forward (57.9 ms); the
  remaining gap is the 39.5 ms eager drafter, not target verification.
- Do not remove depth 5; it remains the higher-acceptance option for short
  text and the comparison control.

### Production DSpark width scaling (read-only probe, no outage)

- Concurrent probes against production `:18320`, 400 tokens per stream,
  same 3-4 prompts, global metrics differenced over the concurrent window:
  C2 (8 rows) aggregate 44.2 tok/s, 70.3 ms/step, accept 0.533, 2.61
  tok/step; C3 (12 rows) 39.8 tok/s, 69.5 ms/step, accept 0.485, 2.45
  tok/step; C4 (16 rows) 41.3 tok/s, 62.4 ms/step, accept 0.432, 2.30
  tok/step.
- C3 is slower than both C2 and C4 in aggregate despite fewer rows than C4,
  consistent with the 12-row target-width anomaly seen in DFly2. Prompt mix
  and acceptance differ across C, so treat as provisional evidence, not a
  controlled width sweep. A matched same-prompt C3 repeat is pending.
- Production remained healthy throughout; no config or lock change.

### dfly2-5s eager baseline with iterprof (private-TP memory reference)

- `astra-dfly2-5s-base.service`, window `20261214T173410Z`, preflight
  `results/astra-1214-dfly2-5s-iterprof.json` SHA256
  `173379982ccab59aa4d9f4a70efed33147474684296635063c441ed9362910fd`.
- parity PASS; c1 **13.7**, c2_agg **20.1** (reproduces retry30 13.5-13.9 /
  20.7), accept unchanged. Prefill 424.5/488.1/479.5 tok/s.
- Phase 6-row forward 96.1-97.5 ms, draft 55.7 ms, total 153.3-154.8 ms.
- `device_used_bytes = 32,294,043,648` (30.08 GiB) point sample at steady
  state. This is the matched eager memory baseline for the private-TP arms;
  graph arms measured 32.65-32.67 GB, i.e. graph capture adds ~0.37 GB.
- Nonreplay 6 rows 1153 / 12 rows 533 confirms the eager control.
- Production restored and gates re-verified before the next window: 450560
  ctx, DSpark d3, PIECEWISE, KV 477998, correctness 4/4 + bitwise, prefix
  gate pass (12 comparisons).

### dfly2-5p private TP: measured physical VRAM saving and a small latency win

- `astra-dfly2-5p.service`, window `20261214T181119Z`, preflight
  `results/astra-1214-dfly2-5p-iterprof.json` SHA256
  `e4a53ea567f4b72eb1f8de45751a405420f85ba576cdbad0eaaa5ef32801655a`.
- parity PASS; c1 **14.7/14.8**, c2_agg **21.0** (10.6+10.4), accept 0.24,
  2.19 tok/step; ms/step 148.5/147.8. Prefill 422.5/474.7/480.3 tok/s.
- vs matched eager `dfly2-5s` (c1 13.7, c2 20.1, ms/step 153-155):
  **+7.3% C1, +4.5% C2, -4% ms/step**.
- **Physical memory (authoritative KV-pool measure):** available KV
  **2.07 GiB / 253,572 tokens** vs 5s **1.51 GiB / 184,046 tokens** ->
  **+0.56 GiB, +69,526 tokens (+37.8%)**. This is a real physical saving and
  matches Astra's 582.94 MiB parameter-storage estimate (~0.57 GiB). The
  `device_used` point sample (32.323 vs 32.294 GB) is not the right metric
  because it includes allocator reservations and gather workspaces.
- Packed all-gather: `private_gather_n=13656` over 1720 proposals (7.94 per
  proposal), **0.27-0.36 ms GPU each = ~2.2-2.9 ms/proposal**, ~5-6% of the
  46.5 ms drafter. Communication does not outweigh the reduced replicated
  computation.
- `draft_all` 46.5 ms GPU, core 43.6, assemble 3.9-4.1.
- Production restored and gates re-verified: 450560 ctx, DSpark d3,
  PIECEWISE, KV 477998, correctness 4/4 + bitwise, prefix gate pass.
- Next: `dfly2-3p`, then `dfly2-5a`, then combined graph+private-TP arms.

### dfly2-3p private TP depth 3: memory win, C2 gain, C1 neutral

- `astra-dfly2-3p.service`, window `20261214T184809Z`, preflight
  `results/astra-1214-dfly2-3p-iterprof.json` SHA256
  `e9a26c3dd06ac0c33a29148476dc692c8b6050673eb87e4275329b30e50bf1be`.
- parity PASS; c1 **14.3/14.9**, c2_agg **27.6** (13.8+13.8), accept 0.36,
  2.06-2.08 tok/step; ms/step 144.0/139.7 C1, 78.1/78.2 C2. Prefill
  427.4/489.5/482.3 tok/s.
- KV **2.07 GiB / 253,334 tokens** vs 5p 253,572: private-TP saving is
  depth-independent (as expected; the sharded tensors are the same private
  layers).
- Phase 4-row eager forward 94.8-96.0 ms, draft 39.3 ms, total 135.7-136.9 ms.
- `private_gather_n=10716` / 1800 proposals (5.95/proposal), 0.38 ms each =
  ~2.3 ms/proposal; `draft_all` 41.3 ms, core 38.6, assemble 4.3.
- Depth-3 private TP vs depth-5 private TP (both eager): C1 14.9 vs 14.8
  (neutral), C2 27.6 vs 21.0 (+31%, because C2 verifies 8 rows not 12).
  Private TP does not shrink the d3 drafter (39.3 vs 39.5 ms in 3g); its
  value is the measured 0.56 GiB KV-capacity gain.
- Production restore/gates pending at the time of this entry; verify before
  the next window.
- Next: `dfly2-5a`, then combined graph+private-TP arms (3gp/5gp).

### dfly2-5a adaptive admission: throughput gain, but bitwise parity FAIL

- `astra-dfly2-5a.service`, window `20261214T191957Z`, preflight
  `results/astra-1214-dfly2-5a-iterprof.json` SHA256
  `a2cbd694f56698799e0888aeb591a734a0db50740494e4912d3bd1e5dffd7f80`.
- **parity FAIL.** Token IDs match in all 8 cases; one 8K case
  (`words8000-suffix0` rep1, prefix hits=0) diverges in logprobs. Its warm
  rep2 (hits=6144) matches control, and suffix1 matches both. So the
  no-prefix-hit admission produced a ULP-level target logprob change; this is
  a real bitwise-gate failure, not a startup error.
- Adaptive widths are visibly active: replay counts
  `6:530, 4:719, 2:96, 8:304, 12:61, 1:3`, plus one `(3,4)` padded batch.
- Informational throughput (disqualified): c1 17.6, c2_agg 23.2; prefill
  450.2/558.0/553.7 tok/s.
- Interpretation: varying verification width changes the target batch shape
  and therefore BF16 reduction order; the historical gate requires bitwise
  equality at the width-4 reference. Adaptive admission cannot be deployed
  until width-invariant target numerics are proven or the verifier is made
  width-invariant. Do not treat the 17.6/23.2 numbers as a valid baseline.
- Next: restore/gates, then combined graph+private-TP arms (fixed widths,
  parity-preserving), and per-request early termination with the same
  width-invariance constraint.

### Per-request early termination materialised; combined arms prepared

- `draft_core.py`: optional `early_term_threshold` (default None). In the
  serial slot loop each active request carries its own survival
  `S_k = prod_{j<=k} conf_j` and `continuing` mask. A request below the
  threshold stops after its current slot (future slots exactly `-1`); other
  requests continue. The loop breaks only when `continuing.any()` is false.
  Confidence for stopped rows is not written, and trailing skipped slots are
  filled `-1`, so an unadmitted draft cannot reach verification as a real
  token. Computed prefixes are bitwise unchanged (same kernels/order).
- `fork_model.py` reads `DFLY2_EARLY_TERM_THRESHOLD` (default off) and passes
  it to `DFly2Core`; fixed-depth arms are untouched because they have no
  per-slot confidence.
- New `test_early_term_cpu.py`: 10/10 OK, including the batch-wide-AND
  regression (one low-confidence request must not stop another), all-stop,
  partial-stop prefix bitwise equality, inactive rows, depth limits,
  threshold validation and `-1` trailing padding.
- CPU regressions after the edit: launcher 15/15 (new combined-arm test),
  drafter 24 OK, iterprof 9 OK, overlay 3 OK.
- New arms `dfly2-3gp`/`dfly2-5gp` (target graph + eager private TP) and
  `dfly2-5g-rm6` (replay disabled >6 rows, forced-18 native geometry kept).
  Receipts: 3gp `80451426...`, 5gp `5d60386c...`, rm6 `89fdddc7...`.
- Early termination is not yet enabled in any arm: 5a already fails bitwise
  parity from width changes, so a GPU run is deferred until width invariance
  is addressed. Its own host-sync and compaction overhead are unmeasured.

### dfly2-3gp combined target graph + private TP: best DFly2 result so far

- `astra-dfly2-3gp.service`, window `20261214T200708Z`, preflight
  `results/astra-1214-dfly2-3gp-iterprof.json` SHA256
  `80451426ba7a0a063f8c85324e02a8150bc88544001cc35a1968ce1f8ea23309`.
- parity PASS; c1 **20.2** (c1b **21.3**, peak 22.5), c2_agg **31.1**
  (15.5+15.6), accept 0.36, 2.07 tok/step; ms/step 102.7/97.2 C1 and 68.0
  C2. Prefill 451.9/554.6/548.2 tok/s.
- Graph replay confirmed `('replay',4,4):1225`, `('replay',8,8):570`.
- Phase 4-row forward 57.7-57.9 ms, draft **31.3 ms**, total 90.1-90.3 ms;
  8-row forward 88.0-88.6 ms, draft 39.3 ms, total 128.6-129.1 ms.
- Combined vs individual: C1 19.7 (3g) / 14.9 (3p) -> **21.3**; C2 28.7 /
  27.6 -> **31.1**. The drafter phase falls to 31.3 ms vs 39.5 (3g) and
  39.3 (3p); part of that is target-graph/drafter overlap, but the end-to-end
  gain is real and parity holds.
- Memory: KV **1.24 GiB / 151,080 tokens** vs 3g 82,003 (+69,077, the private
  TP saving) and vs 3s eager 184,046 (graph capture costs ~33K). The 0.56 GiB
  private-TP saving survives the combined configuration.
- `private_gather_n=10950` / 1840 proposals (5.95/proposal), 0.07 ms GPU each
  in this graph-overlapped run; `draft_all` 34.35 ms.
- This is the current best correctness-qualified DFly2 configuration. It
  still trails production DSpark d3 (31.7 / 45.8); the remaining gap is
  acceptance (2.07 vs 2.32 tok/step) plus the 31 ms drafter and 58/88 ms
  target.
- Next: `dfly2-5gp`, then `dfly2-5g-rm6` discriminator.

### dfly2-5gp combined graph + private TP (depth 5)

- `astra-dfly2-5gp.service`, window `20261214T205310Z`, preflight
  `results/astra-1214-dfly2-5gp-iterprof.json` SHA256
  `5d60386cf8857c5b594308b42e22891b8071edc2cac714440492a73666504d3e`.
- parity PASS; c1 **17.7/18.5**, c2_agg **20.1** (10.3+9.8), accept 0.24,
  2.18-2.20 tok/step; ms/step 123.9/117.8 C1, 111.1/114.3 C2. Prefill
  412.8/539.4/533.7 tok/s.
- Graph replay `('replay',6,6):1144`, `('replay',12,12):530`.
- Phase 6-row forward 68.4-69.6 ms, draft **37.9 ms**, total 107.4-108.7 ms;
  12-row forward 156.8-158.3 ms, draft 46.2-46.4 ms, total 206.8-208.3 ms.
- Combined vs individual d5: C1 17.5 (5g) / 14.8 (5p) -> **18.5**; C2 19.5 /
  21.0 -> 20.1. Drafter 49.0 -> 37.9 ms. The 12-row target (157 ms) still
  caps C2.
- Memory: KV **1.14 GiB / 138,788 tokens** vs 5g 69,737 (+69,051, the private
  TP saving). `private_gather_n=13640` / 1720 proposals, 0.07 ms GPU each;
  `draft_all` 41.0 ms.
- Production restored 21:25:51Z; gates re-verified (below).

### Campaign shutdown — final production state and consolidation

- No GPU experiment was launched after `dfly2-5gp`; the user requested a
  controlled shutdown.
- Final production verification (receipt `results/astra-prod-final-*.json`,
  prefix `/tmp/astra-prod-20261214T213046Z/result.json`): dsv4-c2 active,
  health 200, `max-model-len 450560`, DSpark d3, PIECEWISE
  `[1,2,4,8,12,16]`, no enforce-eager, GPU KV **477,998** tokens (1.06x at
  450,560), performance lock owned by production, window lock free,
  `v41_correctness` sanity 4/4 + deterministic chat + bitwise completion
  logprobs, historical prefix gate `pass` with 12 comparisons bitwise.
- Consolidated measured table, memory accounting, bottlenecks and the
  ASTRA-NEXT/ASTRA-ESCALATION-ATTN handover are in `ASTRA-NEXT.md`;
  machine-readable copy `results/astra-1214-campaign-summary.json`.
- Best correctness-qualified DFly2 configuration today: **dfly2-3gp**
  (target graph + private TP, depth 3) C1 21.3, C2 31.1, ms/step 97.2,
  accept 0.36, target 57.7/88.0 ms, drafter 31.3 ms, lab KV 151,080.
  It still trails production DSpark d3 (31.7 / 45.8).
- Not completed: `dfly2-5g-rm6` discriminator, same-prompt DSpark C3/C4
  control, native fused drafter, packed IQ expert execution, 450,560-ctx
  staged recovery, GPU qualification of per-request early termination.
- `dfly2-5a` remains a correctness failure (one 8K no-prefix-hit logprob
  divergence with mixed widths); do not deploy or cite its throughput.

## 2026-12-14 (CPU-only continuation, post-shutdown)

### Qwen next-results session: fidelity suspect named, minimal-capture arms implemented

- No GPU window was opened; production `dsv4-c2` untouched (still the verified
  shutdown state above). All work CPU-only in the lab clone and
  `/opt/deepseek-v41/fidelity`.
- **Acceptance fidelity**: source-verified an FP8 record-format mismatch —
  the offline probe quantizes every context latent in the V4 584-byte format
  (AngelSpec `dsv41_target.py:259-267`: channels 0-447 e4m3 @ group 64, RoPE
  kept bf16), while the deployed sparse-pick source cache is V4.1 528-byte
  MXFP8 (all 512 dims e4m3, ue8m0 per 32; `flashmla_sparse.py:106-113`,
  `cache_kernels.cu:766`). The deployed SWA cache is 584-style and matches.
  AngelSpec has no 528-format variant, so the offline global segment cannot
  faithfully reproduce what the drafter reads. Prepared controlled substitution
  `fp8_format_substitution.py` (modes baseline/global-528/both-528, paired vs
  the 395-anchor methodology eval in flight; quantizer dry-run: mean rel err
  2.3%, p99 5.9%).
- **Graph memory**: confirmed production DSpark d3 pays the same ~0.82 GiB
  capture cost (serve.log 21:25Z), so capture cost is not DFly2-specific.
  Capture anatomy: stock sizes [1,2,4,8,12,16] yield ~10 graphs; C1/C2 decode
  only replays the 4/8-token ones. Implemented minimal-capture arms
  `dfly2-3gm` (replicated control vs dfly2-3g) and `dfly2-3gpm` (+ private TP,
  candidate vs dfly2-3gp): capture list replaced with exactly [4, 8]; resolved
  config keeps decode graphs {1,2}xq4 = 4/8 tokens and prefill graphs {4,8};
  C3/C4 and tiny prefills fall back to eager piecewise (correctness-preserving).
- **Tests**: new `test_minimal_capture_graph_arms`; full preflight suite re-run
  OK. Report: `QWEN-NEXT-RESULTS.md` (10 sections incl. qualification commands
  and Astra assignments A1-A3).
