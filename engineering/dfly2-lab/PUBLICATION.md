# Recovered DFly2 development

This branch preserves lab HEAD a97c883 plus the uncommitted Astra, DeepSeek
and Qwen contributions recorded per-file in the source manifest.
QWEN-NEXT-RESULTS.md is the latest CPU continuation; ASTRA-NEXT.md is the latest
consolidated measured GPU campaign. DFly2 has not replaced production DSpark.

Original source hashes, original Git revision metadata, and published hashes
remain separate. Publication substitutes infrastructure paths, makes two CPU
test paths portable, and treats absent native binaries as skipped ABI checks.
The original working tree and REVISIONS/PINS have not moved. Regenerate
preflights for a newly materialized environment; do not relabel old receipts.

From the repository root, with a separate CPU-capable venv:

```bash
$VENV/bin/python -B engineering/scripts/run_lab_cpu_tests.py --scratch /path/to/new-test-layout
```

The helper copies only source and model config/index metadata into the test
layout. Inert empty files satisfy renderer existence checks; they are never
loaded as native binaries. The ABI check skips an unbuilt library. This is
CPU regression coverage, not model loading or GPU qualification.

Latest key status: combined d3 graph/private-TP 21.3 C1 / 31.1 C2 at 34816
context; adaptive 5a fails a logprob gate; early termination and minimal
capture [4,8] candidates are CPU-tested only. FP8 global-record format is an
investigation hypothesis with missing raw-cache and native-logit evidence.
