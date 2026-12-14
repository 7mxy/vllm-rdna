# Saved benchmark methodology

The primary receipt is `evidence/production-20261214/result.json`; adjacent
`speed.txt`, `c1.txt`, `c2a.txt` and `c2b.txt` retain only counters and timings.
All table figures can be recomputed from those files. 32K prefill is 515.5
tok/s, rounded to 516. C1 means are 31.7 tok/s, 73.0 ms/step, 0.44 acceptance
and 2.32 emitted tokens/step. The benchmark had a missing-reference parity error.

The existing `benchmarks/window_driver.py` warms the selected instance, runs
frozen-reference gates, probes prefill, then one and two concurrent streams.
Decode probes use the three synthetic prompts in `real_decode_probe.py`,
temperature zero and 400 output tokens. C2 is the sum of stream means;
`c2_overlap_agg`, when available, uses a distinct common-overlap calculation.
Do not mix these metrics or compare traced/event-synchronized runs with clean
throughput without their stated instrumentation caveats.

Example on a separately started, isolated reproduction endpoint:

```bash
BASE=http://127.0.0.1:18321
PYTHON="$VENV/bin/python"
"$PYTHON" engineering/benchmarks/real_decode_probe.py "$BASE"
"$PYTHON" engineering/benchmarks/prefill_probe.py "$BASE" 8000
```

Inspect each saved driver's CLI before execution: several historic orchestration
scripts contain lab-specific service/window controls and absolute layouts.
They are archived source, not installation commands. The production launch argv,
enabled environment and native binary fingerprints are in
`provenance/deployed-process.json`. The original measurement's hardware was four
V620 32 GB cards; no throughput projection is presented as a measurement.
