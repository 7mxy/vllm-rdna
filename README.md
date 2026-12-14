> **Experimental DFly2 branch.** See [publication notes](engineering/dfly2-lab/PUBLICATION.md), [latest measured campaign](engineering/dfly2-lab/dfly2/ASTRA-NEXT.md) and [latest CPU continuation](engineering/dfly2-lab/dfly2/QWEN-NEXT-RESULTS.md). Production continues to use DSpark on `main`.

# DeepSeek V4.1 Flash on four AMD Radeon PRO V620 GPUs

Production engineering for **DeepSeek V4.1 Flash 1017 IQ2 inference on AMD
RDNA2 gfx1030**: four 32 GB Radeon PRO V620 GPUs, **128 GB aggregate VRAM**,
TP4/EP4, DSpark speculative decoding and a 450,560-token maximum context.

`main` preserves the deployed **20261213-combo** implementation and its saved
qualification evidence as inspected on 14 December 2026. The root vLLM source
is upstream `opengfx1030/vllm-rdna@9031c79a047b54d19e96b2105c74e7c45fa3be1e`
plus the three recorded local modifications. The earlier `deepseek-v4` branch
and every existing remote branch remain in history.

## Numerical correctness comes first

Saved final gates report **4/4 sanity cases**, deterministic chat, repeated
completion **bitwise logprob parity**, and **12 prefix comparisons with identical
token IDs and logprobs**. These claims cover the recorded synthetic workloads,
the frozen reference and the tested batching/attention geometry. They are not
a claim of universal bitwise equivalence across all prompts, shapes, frameworks
or arithmetic implementations. [Correctness scope and receipts](engineering/CORRECTNESS.md).

Canonical sparse-index consumption ordering and fixed attention split geometry
are part of the numerical contract. Adaptive DFly2 verification failed one
8K logprob gate even though token IDs matched; that candidate is experimental.

## Established production measurements

| Metric | Saved result |
|---|---:|
| C1 decode | 31.7 tok/s |
| C2 aggregate decode | 45.8 tok/s |
| 8K prefill | 525 tok/s |
| 32K prefill | 516 tok/s (515.5 measured) |
| Maximum configured context | 450,560 tokens |
| Reported KV cache capacity | 477,998 tokens |
| Mean iteration latency | 73 ms |
| Mean emitted tokens per iteration | 2.32 |
| Mean speculative acceptance | 44% |

These are measured reference results from `/tmp/prod-bench-20261214`, not
projections or a fresh benchmark of this publication checkout. C1 averages
three greedy 400-token synthetic coding/explanation probes; C2 sums the two
concurrent streams' mean decode rates. Prefill uses 2,007/7,994/32,066 prompt
tokens, with rate reported by the existing probe. The quoted C2 metric differs
from the driver's separately defined simultaneous-overlap metric. Arithmetic
means of per-prompt rates/ratios need not equal ratios of total counts.

The benchmark's own parity entry records a **missing-reference-file error**.
Correctness qualification comes from the separate final saved gates, not that
entry. Raw metric-only receipts and their exact commands are retained in
[evidence](engineering/evidence/production-20261214) and
[methodology](engineering/BENCHMARKS.md). Results vary with request mix and load.

## What production actually enables

| Feature | Deployed implementation / evidence |
|---|---|
| IQ2 routed experts, native quantised kernels | Frozen `kp_v41_iq`; h5g k32, all 384 experts; tensor-specific GGML types in model manifest |
| Four-GPU TP/EP | `--tensor-parallel-size 4 --enable-expert-parallel`; deterministic host/GPU exchanges |
| Expert caching and trimming | 51 hot experts/layer, LRU slots 21, **LFU** decay 0.95/admission 2; trim after 2,048-token steps |
| DSpark | Depth 3; DFly2 has not replaced it |
| GPU graph execution | PIECEWISE, capture sizes `[1,2,4,8,12,16]` |
| Exact prefix caching | Enabled, retention/alignment 2,048; frozen runner hooks |
| Sparse MLA and index handling | Native RDNA2 sparse MLA, deterministic top-k and canonical prefill/decode consumption |
| NVMe Engram and host tiers | IQ4_NL Engram, batched NVMe reads, page cache, host expert pool 25 GiB/rank and pin pool 2 GiB |
| ARC | Implementation exists in upstream KV-offload policies; **not selected by the observed deployment** |

The deployed target uses BF16 activations with its tested native/vector paths,
FP8 KV, `--cpu-offload-gb 0`, 4,096 batched tokens and GPU utilization 0.96.
Do not replace this with a generic RDNA recipe's defaults. The measured stack
is Python 3.12, vLLM 0.34, PyTorch `2.13.0+rocm10.1.0`, ROCm SDK 10.1 and
Triton `3.8.0+git669b31ac.rocm10.1.0`.

128 GB is the aggregate **GPU VRAM** figure. **128 GB system RAM has not been
qualified** by these receipts. Host RAM, shared-memory, model storage and
NVMe requirements remain material. [Build, installation and limitations](engineering/REPRODUCIBILITY.md).

## Development branches

| Branch | Purpose |
|---|---|
| `main` | Deployed production snapshot, source hashes, tests and documentation |
| `experimental/dfly2` | Latest recovered DFly2/Astra/DeepSeek/Qwen source and final reports |
| `experimental/rdna2-kernels` | Unqualified native kernel candidates and source history |
| `research/acceptance-fidelity` | Reference scoring, matched replay and greedy anchor simulation |

The latest saved combined DFly2 d3 graph/private-TP arm measured **21.3 tok/s
C1 / 31.1 aggregate C2**, acceptance 0.36, 2.08 tokens/step, at **34,816 context
with 14 GiB CPU offload**. It passed its recorded historical parity gate but
does not establish production's 450,560-token capacity. Private TP recovered
about 0.56 GiB/rank available KV; graph capture cost about 0.83–0.93 GiB.
Early termination and newer candidates require the qualification stated in
their own final reports. [Experimental status](engineering/EXPERIMENTS.md).

## Source integrity and redistribution

Publication uses an isolated checkout. No source commit, pin, working tree,
deployment configuration, process or GPU experiment was changed or launched
in production. Original hashes, sanitized hashes, upstream revision mapping,
native binary fingerprints and exclusions are under [provenance](engineering/provenance).
Relocated source is **not freshly GPU-qualified** by this publication task.

Weights, GGUF/Engram data, production tensors, raw private prompts/completions,
environments, binaries, core dumps and large traces are excluded. Download and
assembly scripts/manifests are included. Exact original target download revision
and historical g2 transport-source recovery remain documented reproducibility
limitations. Upstream Apache-2.0 and llama.cpp MIT notices are preserved;
model licences remain separate. [Attribution](engineering/LICENSING.md).

Inherited workflow definitions are archived as inert source under
`engineering/history/upstream-workflows`; publication does not enable upstream
GPU CI or package-publishing automation. The upstream project README remains
at [docs/rdna/UPSTREAM_README.md](docs/rdna/UPSTREAM_README.md).
