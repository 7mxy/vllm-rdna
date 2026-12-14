# DFly2 lab HANDOVER (for Codex)

## CURRENT (2026-12-14 21:30Z) — graph + private-TP campaign, production restored

No GPU window is running. Production `dsv4-c2` is fully restored and gated:
health 200, `max-model-len 450560`, DSpark d3, PIECEWISE
`[1,2,4,8,12,16]`, no enforce-eager, GPU KV **477,998** tokens, performance
lock owned by production, window lock free, `v41_correctness` sanity 4/4 +
deterministic + bitwise completion logprobs, historical prefix gate `pass`
(12 comparisons bitwise).

Best correctness-qualified DFly2 configuration: **dfly2-3gp** (target-only
breakable PIECEWISE + eager private-TP drafter, depth 3) C1 **21.3**,
C2 agg **31.1**, 97.2 ms/step, accept 0.36, target 57.7/88.0 ms, drafter
31.3 ms, lab KV 151,080. It still trails production DSpark d3
(31.7 / 45.8). Depth 5 combined (dfly2-5gp) is C1 18.5 / C2 20.1.

Consolidated measured table, memory accounting, bottlenecks, the 12-row
attention escalation and the 450,560-ctx recovery plan are in
`ASTRA-NEXT.md`; the attention microbenchmark assignment is
`ASTRA-ESCALATION-ATTN.md`; machine-readable results are
`results/astra-1214-campaign-summary.json`.

Key outcomes: target PIECEWISE replay is proven (`replay` counts, zero decode
fallback) and gives ~-32% target latency at 6 rows; private TP gives a
measured +0.56 GiB / +69.5K-token KV gain and survives the combined config;
graph capture costs ~0.83-0.93 GiB available KV; `dfly2-5a` adaptive
admission FAILS bitwise parity (mixed widths change target logprobs) and is
not deployable; per-request early termination is CPU-tested (10/10) but not
GPU-qualified.

Do not launch a window without explicit authorisation. Open items are listed
in `ASTRA-NEXT.md` §Open items.

## HISTORICAL (superseded): common target-path investigation; Retry15 running (18:49Z)

**Do NOT duplicate `dfly2-retry15.service`**, invocation
`85b3f60dd2ae40a98f0070745e82ce35`,activated18:49:19Z. Arm
`dspark3-match`: eager DSpark3 width4,only the armed p00 request receives
the first2proposal prefixes copied from saved6row inputs. Greedy verifier
unchanged. This is NOT a performance arm; normal historical parity runs before
arming and is unforced. Source-pinned plan `launch/width_plan.json` is hashed
into the receipt environment and checked again on worker initialization.
Receipt `results/phase2b-retry15-dspark3-match-preflight-20261213.json`, SHA256
`10d4e5533dbe07eeadd55181d376031ea0f252f6605b54cafd7d1209397ac2a0`.

Retry14 DSpark5 completed:640clienttokens,165speciterations,825proposals,
474accepted(2.8727/spec),25.862s with traces,NOT clean timing. ParityFAIL.
All3saved target traces compare bitwise against13 at all918recorded boundaries
each(prefill,pos14,pos15). COMPLETE640tokenclientcontinuations AND returned
logprobs match exactly betweenDFly2andDSpark5. Receipts
`phase2b-retry14-dfly2-dspark5-target{1,2,3}-20261213.json` and
`phase2b-retry14-dfly2-dspark5-client-20261213.json`. Thus not DFly2 bringup.
Width dependence remains a hypothesis until smaller-width evidence; eager vs
PIECEWISE is also a controlled difference from production. Do not assert
attention/MoE/threshold4 as the root cause yet.

Retry14 restoration FULLY verified:standard sanity4/4,deterministic chat and
completion-logprob repeats;ALL8historical token/logprob comparisons bitwise.
Receipts `results/phase2b-retry14-production-correctness-20261213.json` and
`results/phase2b-retry14-production-parity-20261213/result.json`. Model450560ctx,
KV477998,DSpark3,10hashes unchanged,idle,health200,productionlock3826226/3826235,
windowlockfree before15. Reverify ALL gates after15.

NEXT after15startup:read `arm0/out/latest/window.log` and force-marker receipts.
Require target2 metadata input IDs overlap exactly with native6row
`[1,7624,768,81624,50997,2703]`,positions14+. Target3 overlap with
`[795,41689,8315,5015,11155,271]`,positions15+. Compare using
`scripts/compare_target_traces.py <native target2> <control target2>
--require-overlap --out <receipt>` and similarlytarget3/prefill.
Known native path `results/phase2-dfly2-5-_ptl3zys/replay/`.
Then localize FIRST differing OUTPUT boundary and build isolated reproducer;
do not invent a target fix before evidence. Target0width1 and intermediate
widths are authorized if discriminating. Correctness scope includes all dynamic
widths,C1/C2/C4,longcontext450560,and bothdecoders. No permanent deployment.

CPUvalidation35run,3skipped,no failures;launcher6/6. Forced-width helper
rejects drift,non-greedy/mixedC1,wrongbonus/history,warmup; uses packed
num_rejected but persistent slots for last_sampled/temperature. Checked actual
stock propose signature/lifetime before launch. Diagnostic-only source, no
verifier edit. Analysis-only comparator now supports strict overlapping-ID/
position checks,not merely row0identity.

Historical review: J35/J36 launcher documents J25exactsmallBLAS,J28up-to16row
smallmatmuls,J33exact9..16rows,not just width4. Those are oldV4runtime assets,
not automatically applicable to currentV4.1. Current frozenkp_gemv g5 configured
MAX_ROWS16,so no confirmed global4rowfalloff. Wait for first divergence.

## LATEST: Retry13 complete; Retry14 DSpark5 control running (18:11Z)

**Do not duplicate `dfly2-retry14.service`**. Invocation
`6cf7977e4c6a4eb682c7e5b365534899`, activated18:11:19Z. This is the
stock DSpark depth5 shape-matched control, NOT DFly2 performance qualification.
Maxlen34816,eager,trace diagnostics; no private DFly2 weights loaded.
Receipt `results/phase2b-retry14-dspark5-preflight-20261213.json`, SHA256
`f3149e87e23601a4efd7b2c52ccdcf22815ea9cf8e4e8749992b246ff06784a8`.
Production was completely restored and verified before this window. No agents.

Retry13 raw window `arm0/out/20261213T172720Z`, native tensors at
`results/phase2-dfly2-5-_ptl3zys/replay/`.640 API tokens,174spec iterations,
870proposed,469verifier-accepted;position139/114/87/71/58. Request38.361s
includes diagnostic copies,not clean timing. Accepted/spec2.6954; API output
including prefill640/174=3.6782; excluding prefill639/174=3.6724.
Verifier output643 excludes initial prefill1. Sampler actually emitted644;
four outputs trimmed at max_tokens:3accepted draft tokens and1bonus in final
full-accept iteration. Visible accepted466 and target174 sum640. Actual
scheduler stop/trim/free methods were CPU-tested via AST extraction, no vLLM
or target edits. GPU follow-up contamination test still required.

Saved analysis receipts:
- `phase2b-retry13-matched-summary-20261213.json`: exact counter reconciliation,
  prompt same as old p00 but generated continuation first differs at index15
  (old1499,new270),so aggregate offline acceptance is not a matched workload.
- `phase2b-retry13-native-cpu-replay-20261213.json`:5/6 native proposals match
  unmodified CPU draft math on identical assembled inputs. Gen57first slot
  native260 vs CPU2689; CPUscore margin0.073410. Later slots diverge accordingly.
- `phase2b-retry13-source-input-checks-20261213.json`: all6captures satisfy
  bonus/anchor/request/positions/canonical short-fill and blockmask checks.
  For the2zero-rejection captures, saved authoritative target norm/row/input
  metadata match exactly. Other selected rows and raw KV bytes not independently
  certified. Sources28/32/36 have ratio1, NOT ratio2 (config20+ is ratio1).
- `phase2b-retry13-close-margin-mtp-exact-config-20261213.json`: first
  numerical difference is MTP fusion PRE-MoE (maxabs0.0032122,rms0.00025235).
  CPU repeat3x bitwise stable. MaxBF16ULP29381 is a near-zero sign crossing;
  maxULP where both magnitudes>0.01 is21. Native-hidden CPU head projection
  scores20.28724/20.30130 both BF16-round20.25. Actual native head logits and
  same-input native repeat variance not yet measured: do not blame only atomics.
- `phase2b-retry13-live-audit-20261213.json`:217 logged proposal forwards,
  zero gaps/invalid active IDs;2missing ITER generations27/221 explicitly
  depth_zero,ineligible. Retry12's17missing generations cannot be individually
  classified retrospectively (no reason logging there); do not claim they were.
- Target1/2/3 inventories: prefill14rows positions0..13;decode6rows14..19 and
  15..20;918tensor boundaries each. All are DFly2,so no cross-path first
  divergence identified without a control. Next compare control target2 with
  native target2 using `scripts/compare_target_traces.py LEFT RIGHT --out FILE`;
  also verify same prompt and preceding input tokens, not positions alone.

Production recovery receipt `results/phase2b-retry13-production-correctness-20261213.json`:
sanity4/4,deterministic chat and bitwise completion repeats pass. Before14:
model450560ctx,KV477998,DSparkd3,10hashes unchanged,lock3655299/3655308,
windowfree,idle,health200. After14 repeat ALL restoration gates.
CPU suite30run/3skipped,no failures;launcher5/5. Performance work begun with
source inspection: existing routed MoE ALREADY consumes packed MXFP4; its
epilogue atomic-adds half2 split-K partials. Do not claim it dequantizes full
experts or select optimizations before actual C1 profiling.

CPU preparation while14loads: header inventory
`results/phase2b-draft-storage-headers-20261213.json` estimates3.0486GiB/rank
(NOT measuredVRAM):1.5820GiBpackedexperts,0.0989scales,0.7075attention,
0.4983hidden correction,0.0977MTPplusothers. IQ3/IQ2expert-only ideal savings
0.3955/0.7910GiB beforemetadata,so quantization alone is insufficient to
establish1.2-1.6GiB. Added isolated UNWIRED `native_profile.py`,2CPUtestspass;
it labels existing module calls and inventories unique registered storage.
Wire only a separate profile arm AFTER current control completes; preserve
reference. Native gate/up already fused,packedweightsexecuted directly; profile
actual C1 before choosing workspace/atomic/dispatch changes. Cap traces100MiB,
gzip,no stack/shape capture,bounded short interval. No Strata/MI-Scream source
claims yet.

## Current state: Retry12 complete; Retry13 not yet launched (17:22Z)

**17:27:19Z UPDATE: Retry13 RUNNING (`dfly2-retry13.service`), invocation
`b2fe6c76e9f64a5a97f9258466d3597a`. Do not start another window.** Editing
recovered after the intermittent service failure; subsequent authorized edits
succeeded without a bypass. Final immutable receipt:
`results/phase2b-retry13b-preflight-20261213.json`, SHA-256
`9209f4726c39e22565a96dcbe1e2ffcc647120cf9c5fe7b889682ac230aad27c`.
Driver CPU fixture now passes, including delayed metrics: it will not declare
settled counters until generation delta equals the API completion count.
Suite26tests,3skipped;launcher5/5;upstream conformance2/2. The original
retry13 receipt predates this hardening; use retry13b, not the old one.
Next: inspect `arm0/out/latest/window.log`, then its matched-request/response,
counter and tensor receipts after startup. CPU replay:
`HIP_VISIBLE_DEVICES= CUDA_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES=
PYTHONPATH=/opt/deepseek-v41/AngelSpec:/opt/deepseek-v41/lab/dfly2
/opt/deepseek-v41/dfly2-data/venv/bin/python -B scripts/replay_live_cpu.py
<RUN>/replay/draft-*.pt --request <OUT>/matched-request.json
--response <OUT>/matched-response.json --out results/retry13-replay.json`.
Expand the draft glob only after files exist; do not pass target traces to the
draft replayer. It loads the original full CPU draft and blocks HIP init.

This section supersedes the historical running-window notices below.
Authorized editing-tool recovery check: this handover update is the first
attempt after the previous organization-policy failure. No alternate writing
method was used to bypass that failure. No subagents are permitted.

Retry12 final post-startup audit: 1,670 forwards with proposal receipts;
2,174 speculative request-iterations, 10,870 proposed draft tokens, 2,760
accepted draft tokens; mean accepted 1.270, emitted samples/spec iteration
2.270. Accepted by position: 1332/757/345/209/117; longest positive forward
streak 26. No missing owner/capture receipts or invalid active proposals among
logged proposal records. Seventeen owner generations without iteration receipts
remain unclassified. These are sampler-derived audit counts, not an isolated
API workload. The earlier 486/655 counters were cumulative across requests.
C1: 11.1 tok/s, approximately 206 ms/iteration, still below DSpark.

Production fully restored after Retry12: model dsv4-flash, maxlen450560,
KV477998, DSparkd3, all configuration hashes unchanged; performance lock held
by production PIDs3465461/3465471 at last verification, window lock free.
Established sanity4/4, deterministic chat and bitwise completion-repeat checks
passed. Restored production also matched all eight historical token/logprob
comparisons bitwise: the experimental parity failure is NOT a stale reference.
Receipts: `results/phase2b-retry12-live-audit-final-20261213.json`,
`results/phase2b-retry12-production-correctness-20261213.json`,
`results/phase2b-retry12-production-parity-20261213/result.json`.

Offline 4.31 is accepted LENGTH including the target bonus: 3.31 accepted
draft tokens and 4.31 total emitted tokens, NOT 5.31 emitted tokens.

Preserved Retry13 candidate: live_replay.py, scripts/replay_live_cpu.py,
launch/driver_replay.py, armed bounded native/intermediate and target traces;
isolated640-token p00 request with before/after counters; diagnostic controls
target0/dspark3/dspark5. Last tests:25 run,3 skipped;5 launcher tests passed.
No new preflight was pinned and no Retry13 launched. Revalidate current source,
test the serial driver with CPU fixtures, pin a new receipt and launch the
existing guarded systemd procedure. The previous attempted extra driver fixture
was denied by the policy service and was NOT applied. User authorizes sequential
guarded retries through correctness/performance; no permanent deployment.

## Retry12 implementation update (2026-12-13, after retry11)

**16:35:14Z: Retry12 is RUNNING as `dfly2-retry12.service`, invocation
`5319f190c0194660870b43d2d0218145`. Do not start another window.** CPU receipt
`results/phase2b-retry12-preflight-20261213.json`, SHA-256
`2313bdc571eafd5f19c5d12f048eab9c07ad041f75127d44458d1cf5eaba24a1`.
Retry11 production restoration was fully verified before launch (see RUNLOG).
Next executable check is read `arm0/out/latest/window.log` and its `unit.log`
after startup, extract explicit `DFLY2_OWNER/PROVENANCE/ITER` generations,
then quantify sustained acceptance and pursue correctness independently.

Retry11's driver finished at 16:21:32Z and its existing guard entered restore.
Do not launch another GPU unit until complete restoration and deterministic
production checks are verified. The historic sections below predate this fix.

**Actual source finding:** `index_q=None` is not proof of a consumer layer.
`vllm/models/deepseek_v41/attention.py:1615-1640` directly fills short-context
logical top-k indices with `fill_short_context_topk_indices` and returns three
None values. Captured layers 28/32/36 are themselves index sources. Each owns
the picks consumed by its following group, while all share the physical buffer.
Normal writes occur in `_sparse_indexer_and_attn:1086-1094`. The short fill is
the newly identified missing publication path; no indexer recomputation needed.

Lab-only wiring is implemented in `capture.py`, `runner_adapter.py`, and
`speculator.py`: hook all eight backbone index sources, publish only the exact
short-fill branch or actual normal indexer operation; bind publication to current
non-dummy target-forward generation, owner, buffer object, request rows and
positions. Record a producer event after writes and identity clones, enqueue a
consumer wait (no host/device global synchronization), then clone picks before
later overwrites. Generation begins only inside the existing non-dummy runner
overlay path. Proposal-finally invalidates all publications. `DFLY2_OWNER`,
`DFLY2_PROVENANCE`, and per-forward `DFLY2_ITER` expose live lineage.

CPU results: launcher tests 4/4; serving-venv regression suite 21 tests, 3 skipped;
full AngelSpec environment `test_draft_core_cpu` 2/2. The latter cannot import
training dependencies in the serving environment, by design; runtime launcher
smoke still passes without those imports. Integrated short-fill/None-query hook,
stale/reorder/rollback/cancellation tests and event-before-read fixture pass.

Completed: retry11 production restore verification, generated NEW retry12
receipt and launched the same guarded command as §5 with `dfly2-retry12`.
Existing driver produces 3x400 C1
tokens plus C2; use per-forward receipts to require sustained acceptance over
at least 512 generated tokens. Do not confuse restored capture with correctness.
Target logprob index 1 diverges from the historic reference in all 8 parity
requests despite same-boot repeat equality; matched DSpark/target controls are
still required independently.

llm2, 2026-12-13 15:49Z. Read this top-to-bottom before touching the lab.
**15:52:51Z update:** Retry11 has started (`dfly2-retry11.service`), with
explicit authorization for sequential guarded windows. Do not relaunch it.
The production receipt below predates this window; verify full restoration
before another run. See RUNLOG.md for the launch receipt.

## 0. Current state in one paragraph

DFly2 loads, executes and serves on all four gfx1030 V620s (TP4), but live
decode acceptance is ~0.10 accepted tokens/step (80 accepted / 792 drafts)
versus the offline probe's 3.09 at depth 5. The root cause is now isolated:
**the target-pick capture records nothing during decode**, so every decode
step is ineligible and the speculator returns five `-1` placeholders; the
verifier therefore emits only the target token. Prefill steps DO capture and
their proposals are correct (examples below). A fix candidate is applied but
**not yet exercised on GPU**: an exact `query_start_loc` fallback in
`swa_request_rows` plus split capture counters. The next action is one guarded
window to confirm decode capture, then the acceptance/correctness gates.

## 1. Production receipt (verify before any window)

- `dsv4-c2` healthy HTTP 200 at 2026-12-13T15:49:01Z.
- Model `dsv4-flash`, root `/opt/deepseek-v41/model-storage/models/V41-IQ2XS-hybrid-local`,
  `max_model_len=450560`, DSpark `num_speculative_tokens=3`,
  `enforce_eager=False`, cudagraph PIECEWISE, KV 477,998 tokens.
- Performance lock `/tmp/dsv4-v620-performance.lock` owned by production
  (PIDs 3132482 flock, 3132499 API at the 15:49 receipt).
- Window control lock `/tmp/dsv41-window-control.lock` free.
- Retry10 (15:01:43Z window) exited its driver at 15:37:04Z and restored
  production; healthy at 15:49:01Z. Result: parity FAIL (logprobs), prefill
  ~375/438/460 tok/s (2K/8K/32K), c1 5.4 tok/s, c2 5.8 tok/s/req.

## 2. What is already fixed (do not redo)

1. **bf16 default dtype** — `fork_model.py` builds/loads/processes the three
   private `DeepseekV4MoE` layers inside
   `set_default_torch_dtype(draft_vllm_config.model_config.dtype)`. Before:
   shared experts/router materialized fp32 and rejected bf16 activations
   (`BFloat16 != float`). After: per-rank `DFLY2_LOAD` private bytes
   `float32 125842312 -> 11809672`, `bf16 1399724032 -> 1456740352`.
2. **2-D bonus** — `req_states.last_sampled_tokens` is `[max_num_reqs,1]`
   (`vllm/v1/worker/gpu/states.py:68`); `runner_adapter.propose` now does
   `.reshape(-1)`. CPU adapter test uses a `[3,1]` tensor.
3. **Probe determinism** — the draft MoE GEMM is ULP-non-deterministic by
   design: `csrc/rocm/mxfp4_dot2_moe.cu:212-234` launches
   `grid.z=ceil(K/256)=20` K-blocks and accumulates with
   `atomic_add_pk4_f16` into a pre-zeroed fp16 output. `_probe_core` reports
   `distinct_positions`/`distinct_runs` in `DFLY2_CORE` and only hard-fails
   under `DFLY2_PROBE_STRICT=1`. Validity (shape/dtype/range) is enforced.
4. **First forward receipt** (retry5): `DFLY2_CORE` on all four GPUs, depth 5,
   valid IDs, shape `[4,5]`, ~192 ms steady state, peak allocated ~30.84 GiB,
   peak reserved ~32.76 GiB. The 192 ms is the **eager draft** for 4 requests
   x 6 slots x 3 MoE layers; live C1 (1 request) measured ~52 ms.

## 3. The open blocker, with exact evidence

Live metrics from `:18321/metrics` during retry10:
`vllm:spec_decode_num_drafts_total=792`,
`vllm:spec_decode_num_draft_tokens_total=3960` (5/draft),
`vllm:spec_decode_num_accepted_tokens_total=80` -> 0.101 accepted/step,
~1.10 tokens/step. Driver displays `accept_rate 0.0`, `tokens_per_step 1.0`.

Every **decode** `DFLY2_SERVE` sample (n=100..1200) is:
`num_tokens=6 sampled=[1] rejected=[5] anchors=[-1] active=[False]
proposals=[[-1,-1,-1,-1,-1]]` (bonus varies).

Every **decode** `DFLY2_ASM` sample is:
`snapshots=True, active=[True], source=[0], anchor=[p+1], eligible=[False]`
with per-layer `chunks=0, found=0, picks_valid=0.0, swa_valid=1.0`.

Prefill steps are healthy and prove the wiring:
- n=3 prefill `num_tokens=2027 bonus=[671] anchors=[2027] active=[True]
  key_valid=1.0 latent_absmean=0.626 proposals=[1257,305,2336,3345,294]`.
  Parity reference completion starts `[671,1257,2004,344,...]`; the first
  proposal `1257` is exactly the target's next token.
- n=4 prefill chunk `num_tokens=6 bonus=[2004] anchors=[2029] active=[True]
  proposals=[344,2619,1610,2599,666]` = the target's next five tokens.

`DFLY2_WRAP` counters at 200 calls: `snap=198 nosnap=2 rec=73 rows_none=127
decode_calls=178 decode_rec=53 decode_norec=125`. So some decode-sized calls
record (prefill chunks) and the real decode steps do not.

Conclusion: capture is **missing during decode**, not stale or mis-associated.
The two candidates were (a) `index_q is None` for the consumer index-source
layers and (b) `swa_request_rows` returning None. Retry11 will distinguish
them via the new counters and `DFLY2_SWAROWS`.

## 4. Change already applied for retry11 (not yet GPU-tested)

- `runner_adapter.swa_request_rows`: keeps the published
  `token_to_req_indices`/`is_valid_token` fast path; if they are missing or
  shape-mismatched, derives the identical packed request index per query row
  from the device `query_start_loc` with
  `torch.searchsorted(qs[1:], arange(n), right=True)`. Exact for contiguous
  query rows, no host sync, no guessed offset. Emits `DFLY2_SWAROWS` with the
  reason (`no_meta/no_t2r/no_valid/t2r_shape/valid_shape`).
- `capture.wrap_sparse_attention` counters now split `iq_none` from
  `rows_none`, plus `decode_iq_none`/`decode_norec`.
- `context.assemble_step` logs `DFLY2_ASM` for the first 3 real calls
  (`anchor>=64`) and every 100th, with `chunks/found/picks_valid/swa_valid`.
- `runner_adapter.propose` logs `DFLY2_SERVE` for first 3, first 3 real, and
  every 100th call.
- `launch/phase2.py` sets `DFLY2_SERVE_DEBUG=1` for non-DSpark arms.

If `DFLY2_WRAP` shows high `decode_iq_none`: the consumer layers pass
`index_q=None` because the owning index-source layer already published the
shared `topk_indices_buffer` this step. The fix is to allow recording when
`attn.indexer is not None` even if `index_q is None`, **provided** the owning
layer (<28) ran earlier in the same forward and the buffer is current; verify
ordering before enabling. If it shows high `rows_none` even with the fallback,
inspect `swa.query_start_loc`/`positions` alignment.

Do NOT change the target verifier to raise acceptance.

## 5. Exact next command (one guarded window)

```
# 1. confirm production healthy and locks
curl -s -o /dev/null -w '%{http_code}\n' http://127.0.0.1:18320/health   # 200
fuser /tmp/dsv4-v620-performance.lock; fuser /tmp/dsv41-window-control.lock

# 2. CPU preflight (prints PREFLIGHT_SHA256; must be run after any lab edit)
cd /opt/deepseek-v41/lab/dfly2
/usr/bin/python3 -IB launch/phase2.py dfly2-5 --maxlen 34816 --diagnostic \
  --receipt results/phase2b-retry11-preflight-20261213.json

# 3. launch detached from this agent's lifetime (systemd --user unit)
systemd-run --user --unit=dfly2-retry11 --collect --property=Type=exec \
  --setenv=XDG_RUNTIME_DIR=/run/user/1000 \
  --setenv=DBUS_SESSION_BUS_ADDRESS=unix:path=/run/user/1000/bus \
  /bin/bash /opt/deepseek-v41/lab/dfly2/launch/window_phase2.sh \
  --authorized-production-outage dfly2-5 34816 1 <PREFLIGHT_SHA256>
```

Why systemd-run: retry2's harness disappeared because it was a child of the
previous agent's shell/session and its EXIT trap never ran. A `--user` unit
survives agent death and runs the harness trap on stop/TERM. Retry10 used
`dfly2-retry10.service` successfully. Monitor with
`systemctl --user status dfly2-retry11` and
`tail -f /opt/deepseek-v41/kernels/kp_v41/arm0/out/latest/window.log`.

Manual restore if the unit ever dies without restoring:

```
exec 7>/tmp/dsv41-prod-recovery.lock; flock -w 60 7
ls -A /sys/class/kfd/kfd/proc | wc -l        # must be 0
fuser /tmp/dsv4-v620-performance.lock         # must be empty
systemctl --user reset-failed dsv4-c2
systemctl --user start --no-block dsv4-c2
# poll :18320/health until 200 (typically 10-12 min)
```
Then verify `max_model_len=450560`, DSpark d3, KV ~478K, lock owned, and run
`kp_v41/arm0/v41_correctness.py` (expect sanity 4/4, deterministic chat and
bitwise completion logprobs).

## 6. Paths

- Lab overlay: `/opt/deepseek-v41/lab/dfly2/` (branch `v41/dfly2-probe`;
  most overlay files are untracked). Key files: `fork_model.py`,
  `speculator.py`, `runner_adapter.py`, `draft_core.py`, `context.py`,
  `capture.py`, `reuse_inputs.py`, `reuse_cache.py`, `checkpoint.py`,
  `native_weights.py`, `launch/phase2.py`, `launch/window_phase2.sh`,
  `launch/serve_phase2.sh`, `launch/sitecustomize.py`, `RUNLOG.md`.
- vLLM fork: `/opt/deepseek-v41/vllm-rdna`.
- AngelSpec: `/opt/deepseek-v41/AngelSpec/angelspec`.
- Draft weights: `/opt/deepseek-v41/dfly2-data/DS-V4.1-Flash-DFly2-B6`.
- Harness: `/opt/deepseek-v41/kernels/kp_v41/arm0/window_tune.sh`.
- Recent arm logs: `.../arm0/out/20261213T150143Z/` (retry10),
  `.../out/20261213T141815Z/` (retry9 real-sample evidence).
- Offline probe: `PHASE2-REPORT.md`, `scripts/score_dfly2.py`,
  `scripts/assemble_dump.py`, `results/phase2-scores-*.json`.

## 7. Memory facts (Phase 2C, not yet optimized)

Per-rank private draft bytes after the dtype fix (retry5 `DFLY2_LOAD`):
`bf16 1,456,740,352`, `int32 1,698,694,656` (packed MXFP4 routed weights:
32 experts x 3 layers x 3 projections), `uint8 106,168,320` (E8M0 scales),
`float32 11,809,672`. `allocated_after 28,995,859,456`, reserved
`32,769,204,224`. Raw checkpoint download ~8.85 GB; per-rank ~2.2 GB. The
lab cap is 34,816 tokens only; production objective is 450,560. Do not
quantize further until native execution and matched memory numbers exist.
The user's quantisation candidates (packed FP4 / IQ4 / IQ3 / IQ2_XXS,
1.2-1.6 GiB/rank) remain a later lever.

## 8. Next gates after decode capture works

1. Confirm decode `DFLY2_SERVE` shows `active=[True]` and real proposals, and
   that `num_accepted_tokens` rises well above 80.
2. Phase 2D exactness: full/partial/zero acceptance, rejection at each slot,
   EOS, max length, KV rollback, positions, cancellation, mixed lengths,
   padding, missing slots, long-context index consistency. Compare against
   target-only and DSpark. The parity logprob mismatch (tokens equal,
   logprobs differ) is still open and must be traced separately from draft
   nondeterminism.
3. Phase 2E: DSpark d3 vs DFly2 d3/d4/d5 at C1/C2/C4, short/4K/32K. DSpark
   baseline ~77 ms/iteration, ~2.5 emitted tokens, 31-32 tok/s C1. At 5.31
   emitted tokens DFly2 needs ~136-148 ms total iteration latency for
   +15-25%. Draft is ~52 ms at C1; target forward ~122 ms; the eager draft is
   currently too slow and the MXFP4 MoE GEMM (20-way K-split, fp16 atomics)
   is the first optimization target.
4. Phase 4 long context: 59K/128K/200K/320K/450K; verify usable capacity.

## 9. Constraints

Guarded sequential GPU windows only, exclusive lock, no sudo, no competing
GPU work, no production change without approval, bit-exact target by default,
do not lower the 450,560 production context, keep lab changes isolated,
preserve rollback snapshots, NVMe ~97% used (28 G free; results need >8 GiB).

## 2026-12-14 12:10Z pointer

Hard unresolved engineering problems are consolidated in `ASTRA-HANDOVER.md`
(native fused DFly2, kp_v41 expert reuse, collectives/launches, graph-safe
functional capture, FP4/IQ quantisation, 450K context, Strata/MI-Scream).
Routine experiment state stays in `RUNLOG.md`.

## 2026-12-14 16:20Z pointer — Astra graph path GPU-qualified

`dfly2-5g` (target-only breakable PIECEWISE, eager drafter, d5, slot
correction, iqcache) passed parity and replayed the target graph on every
decode step: `('replay',6,6):1177`, `('replay',12,12):538`, zero decode eager
fallback. Acceptance unchanged at 0.24 / 2.21 tokens per step. C1 phase
`forward` fell 98.5 -> 66.8 ms and clean c1b rose 13.5-13.9 -> 17.2 tok/s;
C2 regressed slightly (12-row replay 152.5 ms vs 142.1 ms eager, c2_agg 19.4
vs 20.7). Production fully restored and verified (450560 ctx, DSpark d3,
PIECEWISE, KV 477998, correctness + historical parity bitwise). Full evidence
and next steps (clean 5g, dfly2-3g, private TP, adaptive) are in `RUNLOG.md`
and `results/astra-1214-dfly2-5g-window-summary.json`.
