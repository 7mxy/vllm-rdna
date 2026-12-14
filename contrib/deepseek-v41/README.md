> Historical publication package. For the current deployed snapshot, use [engineering/production](../../engineering/production/README.md). This earlier launcher is retained for history and does not select the 13 December frozen combo.

# DeepSeek V4.1 Flash runtime for vLLM on RDNA2 (gfx1030)

This directory holds what our production V4.1 server loads on top of the vLLM tree. That means Python import hooks, the HIP kernels they call, a launcher and tests. vLLM itself is unchanged except for two files committed alongside this directory: deterministic indexer column order and a full-tail replay switch.

The status, numbers and quant/Engram tables are in the [top-level README](../../README.md).

## Layout

| Path | What it is |
|---|---|
| `hook/sitecustomize.py` | Installs post-import hooks into vLLM. Each hook has its own `DSV4_KP_*` switch, default off |
| `runtime/kp_v41_iq.py` | Loads routed experts in place from the GGUF (IQ2_XXS / IQ2_XS / IQ2_S / IQ3_XXS). Hot experts live in VRAM, cold ones in a shared pinned host pool, and LFU caching moves them between the two. Also handles the prefill exchange/balancing |
| `runtime/kp_v41_engram_iq4.py`, `kp_v41_engram_nvme.py`, `kp_v41_engram_pc.py` | Engram IQ4_NL table backends: pinned host RAM, or rows read from NVMe on demand |
| `runtime/kp_v41_gemv.py`, `kp_v41_mhc.py`, `kp_v41_compmm.py` | Fixed-order decode GEMV, mHC and compressed-attention matmuls |
| `runtime/kp_v41_reduce.py`, `kp_shm_reduce.py`, `kp_v41_dmaar*.py`, `kp_v41_gather.py`, `kp_v41_xchg.py` | Rank-ordered all-reduce, all-gather and exchange through host memory. They replace RCCL collectives, which gave wrong data on our P2P-off host |
| `runtime/kp_v41_topk_replay.py` | Exact replay of the ragged top-k metadata kernels (production since 2026-12-05) |
| `runtime/kp_v41_idxfix.py`, `kp_v41_topk_fallback.py`, `kp_v41_rdna_decode.py`, `kp_v41_rocm_nosync.py` | Indexer and decode-path fixes for gfx1030 |
| `runtime/` (others) | Lab tools that are off unless switched on: profiling, dumps, balancing experiments, DSpark probes |
| `kernels/{iq,gemv,route,idxk,mhc,gred,a2a}` | HIP sources plus a CPU-only build script for each |
| `data/hist-iq1` | Expert-usage histogram used to choose which experts stay in VRAM |
| `tools/make_iq_model.py` | Builds the hybrid model dir: dense + router safetensors, plus a manifest pointing into the GGUF expert shards |
| `tools/ref_capture.py` | Captures greedy texts and logprobs to compare against a reference |
| `serve/serve_v41.sh`, `serve/shm_precheck.sh` | Production launcher, and a `/dev/shm` check that also removes stale segments |
| `tests/` | `*_cpu.py` run without a GPU. The others need one V620 and the model files |

## Kernel sources and builds

The sources are byte-identical to the ones our production libraries were built from, with one exception (below):

| Library | Tag | Source |
|---|---|---|
| `kernels/iq` | k19 | `kp_iq.cu` |
| `kernels/route` | r4 | `kp_route.cu` |
| `kernels/gemv` | g5 | `kp_gemv.cu` |
| `kernels/idxk` | x1 | `kp_idx.cu` |
| `kernels/mhc` | m1 | `kp_mhc.cu` |
| `kernels/a2a` | a1 | `kp_a2a.cu` |
| `kernels/gred` | g2 | `kp_gred.cu`. **Later revision** than the g2 production build. The added code sits behind `KP_DIRECT_GATHER_BUILD`. A default build has not yet been checked against our production bits |

Build each one with the venv's ROCm SDK. This is CPU-only, so no GPU is needed. Example:

```
cd kernels/iq && $PYTHON build.py k19
cd ../route && $PYTHON build.py r4
cd ../gemv && $PYTHON build.py g5
cd ../idxk && $PYTHON build.py x1
cd ../mhc && $PYTHON build.py m1
cd ../gred && $PYTHON build_kp_gred.py 2
cd ../a2a && $PYTHON build_kp_a2a.py 1
```

The launcher expects the libraries at `kernels/<name>/build/<tag>/`. Set `ROCM_SDK_DEVEL` if the SDK isn't in the venv.

Not included: newer lab kernels for UD-IQ3_XXS (IQ3_S / Q3_K) and the 8K-step prefill work. Both are still experimental.

## Running

1. Get the ISTA-DASLab `DeepSeek-V4.1-Flash-1017-GSQ-RCO` IQ2_XS GGUF and its `Engram-IQ4_NL` GGUF. Get the REAP192 MXFP4 checkpoint for the dense/DSpark tensors, plus Engram shards 47/48 from the base repo. Then run `tools/make_iq_model.py`.
2. Build the kernels (above). `pip install gguf` into the venv.
3. Host: `echo Y > /sys/module/amdgpu/parameters/no_system_mem_limit` (as root), `/dev/shm` with 110 GiB or more free.
4. `serve/shm_precheck.sh && PYTHON=... MODEL_DIR=... ENGRAM_IQ4=... serve/serve_v41.sh`. Boot takes 20 to 40 minutes.

`ENGRAM_MODE=auto` pins the Engram table in RAM on hosts with 240 GiB or more. Otherwise it reads Engram rows from NVMe, which is exact and about 5% slower in decode.

This launcher is a cleaned copy of our production one. The flag values are the same, and paths are derived from this directory. It has not been booted from this exact checkout yet.

## Third-party code

`kernels/iq/kp_iq_tables.h` and the dequantization math in `kernels/iq/kp_iq.cu` are ported from llama.cpp b11870 (`ggml/src/ggml-common.h`, `ggml-cuda/dequantize.cuh`), MIT License, Copyright (c) 2023-2026 The ggml authors. See `NOTICE`.
