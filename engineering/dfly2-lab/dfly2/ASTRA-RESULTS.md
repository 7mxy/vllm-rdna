# Astra 2026-12-14 — experimental code, not GPU qualified

Dirty tree `qwen/continuation-20261214`, HEAD a97c883, pins unchanged. No outage or deployment. Production active, health 200, performance lock holders both in dsv4-c2.service. Old Qwen receipts retained for history only. Generated ten replacement `results/astra-1214-*-iterprof.json` receipts at 34816. No new throughput, physical savings, parity or live acceptance result.

## Boundaries

* speculator.py, runner_overlay.py, capture.py: target-only breakable PIECEWISE, no FULL/compiled-only graphs or tensor tracing. Draft stays eager. The fork records `_sparse_indexer_and_attn` as an eager callable; our break surrounds the frozen nested replay, **not** its recorded graph body. Indexer short fill is disabled during stream recording (attention.py:1620); replay publishes from the non-null query path after the real sparse operation. Check input addresses and shared storage; clone identities/picks before overwrite. Missing layer publications abort PW; missing or ambiguous rows remain ineligible. Current normalized target output, rollback-selected rows and existing live KV tables feed the private core. Step boundary clears abandoned generations on next execute, errors and sample exit. Dummy steps never open generations. Verify this on-device including mixed prefill, padding, rejection, cancellation, EOS and request-slot reuse.
* iteration_prof.py: `draft_all` brackets both speculators' entire propose call, not the final phase mark (0.04 ms is not DSpark cost). Excludes prepare_propose and scheduler. `target` includes execute_model overhead; use phase forward for target-only. Routes count successful target `_replay` calls vs nonreplay (includes first recordings and eager), real/padded rows; device used is a point sample, not peak. `private_gather` per-call mean times count / draft_all count gives gather ms per proposal. Cumulative means: difference weighted totals between flushes, not means. Window selector 2 propagates --iterprof through both receipt checks; 0 clean and 1 diagnostic unchanged.
* dfly2-5a: upstream config/vllm.py:3320 and adaptive_verification.py:601–638 require FULL and tolerate mismatched host/device query lengths only on supported backends. Do not enable that route. Instead proposal_budget.py invokes the existing manager before synchronous scheduling, scratch offsets, per-request resets, record_confidences, get_num_tokens and reallocate_drafts; return actual placeholder lengths. Uses current batch as next batch estimate. Two host reads, synchronous scheduling and provisional cost curves are significant confounds. Validate scheduler consumes widths before benchmarking. No automatic correction skipping based on future admission; explicit runner depth limits correction/head only, B6 unchanged. FP32 model top-1 softmax via one projection and one packed max/id/log-partition gather, **not** calibrated acceptance. Validate gfx1030 gather against fixed IDs, fit conditional reliability only on reached slots and test held-out live traces. Verify per-rank counts agree. No kernel optimizations attempted before reliable graph measurements.

## Qualification (DeepSeek)

CPU discovery under dfly2 venv with AngelSpec, GPUs hidden, OMP_NUM_THREADS=1 and DFLY2_TEST_RUNNER set: 85 pass, 2 skip; launcher 14 pass; profiled adaptive runner rewrite 3 pass. Replay and admission tests simulate boundaries, not actual HIP/Triton. `git diff --check` and shell syntax passed.

One window at a time. Confirm health, production-only GPU/lock ownership, free window lock, historical production gates below and no competing work before launch. From lab dfly2 directory:

```bash
L=/opt/deepseek-v41/lab/dfly2
K=/opt/deepseek-v41/kernels/kp_v41/arm0
arm=dfly2-5g
stamp=$(sha256sum "results/astra-1214-$arm-iterprof.json" | cut -d' ' -f1)
/usr/bin/python3 -IB launch/phase2.py "$arm" --maxlen 34816 --iterprof --verify "$stamp" >/dev/null &&
systemd-run --user --unit="astra-$arm" --collect --property=Type=exec \
 --setenv=XDG_RUNTIME_DIR=/run/user/1000 --setenv=DBUS_SESSION_BUS_ADDRESS=unix:path=/run/user/1000/bus \
 /bin/bash "$L/launch/window_phase2.sh" --authorized-production-outage "$arm" 34816 2 "$stamp"
```

Monitor unit and `$K/out/latest/window.log`, `unit.log`; wait for full restoration. HANDOVER §5 for emergency recovery. Verify health 200, DSpark d3 PIECEWISE, 450560 context and KV capacity, then:

```bash
tag=$(date -u +%Y%m%dT%H%M%SZ)
/usr/bin/python3 -B "$K/v41_correctness.py" http://127.0.0.1:18320 "$L/results/astra-prod-$tag.json"
P=/opt/deepseek-v41/rebase-evidence/performance-implementation-20261129
/usr/bin/python3 -B "$P/prefix_probe.py" --expect-prefix on --base http://127.0.0.1:18320 --out "/tmp/astra-prod-$tag" --reference "$P/P1-prefix-control-001/result.json"
```

Reject any token/logprob difference, failed sanity/determinism, zero sustained acceptance or no steady graph replay. Matrix eager/PW: dspark3n/3g, dfly2-3s/3g, dfly2-5s/5g. Compare equal real/padded rows per concurrency; width within mode, mode within width. Isolate padding with same real rows at different buckets; kernel attribution still requires traces. Repeat clean without --iterprof (fresh receipt, selector 0). Compare 5p/3p to corresponding eager s arms; 582.94 MiB/rank is calculated parameter storage only. Repeat survivors at --maxlen 450560 with fresh receipts. Match teacher-forced replay by request, absolute anchor and accepted prefix, not recurring token ID; separate draft accepts from client emissions. Full matrix, calibration, matched replay, native kernel work and context qualification remain open.
