# vLLM for DeepSeek V4 Flash and V4.1 Flash on AMD RDNA2 (gfx1030, Radeon PRO V620)

This is a fork of [`opengfx1030/vllm-rdna`](https://github.com/opengfx1030/vllm-rdna) (vLLM v0.34 plus the RDNA2 port), tuned for **DeepSeek V4 Flash** and **DeepSeek V4.1 Flash** on **4x Radeon PRO V620 (32 GB each, 128 GB VRAM total)**. General RDNA work goes upstream first. Merged so far: [#232](https://github.com/opengfx1030/vllm-rdna/pull/232), [#233](https://github.com/opengfx1030/vllm-rdna/pull/233), [#234](https://github.com/opengfx1030/vllm-rdna/pull/234). Open: [#235](https://github.com/opengfx1030/vllm-rdna/pull/235). This fork carries the DeepSeek-specific parts that are not upstream yet.

- **This branch (`deepseek-v4`)**: V4.1 Flash. It is the vLLM tree we serve from (upstream `rdna_extras` at `9031c79a0` plus two indexer/replay changes) and the runtime in [`contrib/deepseek-v41/`](contrib/deepseek-v41/README.md), which holds the hooks, HIP kernels, launcher and tests.
- **Branch [`reference/dsv4-gfx1030-bf16-exact`](https://github.com/7mxy/vllm-rdna/tree/reference/dsv4-gfx1030-bf16-exact)**: V4 Flash, with BF16-exact kernels.

The upstream README is kept at [`docs/rdna/UPSTREAM_README.md`](docs/rdna/UPSTREAM_README.md).

**Exact by default.** Every config listed as validated is bitwise-reproducible: for a given prompt, greedy token IDs and logprobs are bit-identical to frozen reference captures, across concurrency 1, 2 and 4 and on long prompts. A faster, non-exact mode exists but is opt-in, and its numbers are not quoted here.

## Status at a glance

| Model | Checkpoint / quant | Status | Max context |
|---|---|---|---|
| DeepSeek V4 Flash | REAP K160, FP8 (e4m3, UE8M0 block scales) dense + MXFP4 experts, BF16 compute, FP8 KV | Validated. Served in production 2026-11-09 to 11-28 | 200K (checked at 202K) |
| DeepSeek V4.1 Flash 1017 | ISTA-DASLab GSQ-RCO **IQ2_XS** GGUF experts (all 384 experts, ~2.2 bpw mix), Engram **IQ4_NL** | Validated. In production since 2026-11-28 | 450,560 |
| DeepSeek V4.1 Flash 1017 | Unsloth **UD-IQ3_XXS** experts | Experimental, kernels not in this release yet | not measured |

## Speed results

All numbers were measured on our host: 4x Radeon PRO V620, TP=4 + expert parallel, P2P off, FP8 KV cache, DSpark speculative decoding with 3 draft tokens. **Every row is exact mode:** it passed the bitwise reference gates described under Correctness. Decode is tokens/s per request at c1, and aggregate across requests at c2 and c4. "Prefill" is prompt tokens/s for one request.

### DeepSeek V4.1 Flash 1017, IQ2_XS experts, Engram IQ4_NL

| Date | Config | Engram / host RAM | Max context | c1 decode | c2 decode | c4 decode | Prefill |
|---|---|---|---|---|---|---|---|
| 2026-11-27 | cand1 | pinned / 251 GiB | 450,560 | 26.3 | 32.0 | 31.4 | 501 @2K, 453 @8K |
| 2026-11-27 | cand2 + NVMe Engram | NVMe on demand / 251 GiB | 450,560 | 25.6 | 35.4 | 35.8 | not measured |
| 2026-11-27 | cand2 (same-day control) | pinned / 251 GiB | 450,560 | 27.1 | 37.6 | 37.1 | not measured |
| 2026-12-05 | **production** (cand3 + fusions + exact top-k replay) | pinned / 251 GiB | 450,560 | 32.0 to 32.5 coding, 29.5 to 31 standard | 45.4 to 45.8 | 42.8 | ~505 @2K, 520 to 535 @8K, 510 to 520 @32K |
| 2026-12-09 | **production, low-RAM** | NVMe on demand / 224 GiB | 450,560 | _pending_ | _pending_ | _pending_ | _pending_ |
| 2026-12-05 | lab: 8K-token prefill steps (not in production yet) | pinned / 251 GiB | 34,816 only | n/a | n/a | n/a | **642 @8K, 634 @32K** |

Long context (cand1/cand2, 2026-11-27): one 440K-token prompt found its needle, with a time to first token of about 19 minutes. Two 242K-token prompts at once took about 19.5 minutes to first token, then decoded at 8 to 16 tok/s each. The KV pool holds 608,750 tokens, so it fits 1 x ~450K or 2 x ~245K to 320K requests.

### DeepSeek V4 Flash, REAP K160 (FP8 dense + MXFP4 experts, BF16 compute)

| Date | Config | Max context | c1 decode | c4 decode | Prefill |
|---|---|---|---|---|---|
| 2026-11-09 | first exact config (graph mode + correctness fixes) | 131K | ~15 | ~34 | ~245 short |
| 2026-11-10 | J20 (tiled split-K prefill, fused FP8 quantize) | 131K | 26.4 | 54.8 | 360 @8K |
| 2026-11-12 | J34 (chunked prefill partials) | 131K | 30.5 | 70.6 | ~500 @32K |
| 2026-11-14 | J35 (indexer top-k split across GPUs) | 200K | ~30 | ~70 | 140K prompt in 306 s (~460), −10% vs J34 |

At 202K tokens (J34 with the top-k fix): time to first token about 8.8 minutes, decode about 34 tok/s. The V4 tree is on branch [`reference/dsv4-gfx1030-bf16-exact`](https://github.com/7mxy/vllm-rdna/tree/reference/dsv4-gfx1030-bf16-exact) ([notes](docs/explore/dsv4-gfx1030-bf16-exact/README.md)).

## Correctness fixes

On this hardware, stock vLLM produced **garbage output** for DeepSeek V4, and several later "speedups" changed bits silently. Every change here passes these gates before it's accepted:

- **Greedy reference texts:** frozen outputs for short, medium and long prompts (up to 21K tokens), at c1, c2 and c4. They must be byte-identical.
- **Logprob bits:** a 59K-token V4 generation, compared by token IDs and teacher-forced logprob bits.
- **Activation compare:** per-layer dumps on 20 layers for prefill changes.
- **Retrieval:** needle tests at 202K (V4) and 440K (V4.1).

| Fix | What was wrong | Evidence | Where |
|---|---|---|---|
| BF16-exact MoE and dense GEMMs | gfx1030 narrowed native BF16 activations to FP16, and the MoE epilogue used FP16 atomic adds, so the output was garbage. Fix: FP32 accumulation, per-slot BF16 rounding and fixed-order (atomic-free) split-K | 59K-token IDs + logprob bits equal the reference in every promotion since 2026-11-09 | reference branch |
| mHC strict FP32 | Clang fused nested `__fmul_rn`/`__fadd_rn` on gfx1030, which changed the rounding. Fix: explicit rounding points | same gate | reference branch |
| Fixed-order TP reductions + canonical indexer indices | The wo_b partial sums and the indexer index order depended on timing | same gate | reference branch |
| EP route loss | Under expert parallelism, the MoE align step used the local expert count, so it dropped routes to other GPUs' experts | CPU tests fail before the fix and pass after | [#232](https://github.com/opengfx1030/vllm-rdna/pull/232), merged |
| Router top-k for unusual expert counts | The sqrt-softplus router kernel lacked REAP-pruned expert counts (e.g. 160) | kernel tests | [#234](https://github.com/opengfx1030/vllm-rdna/pull/234), merged |
| Fixed-order FP32 GEMV | Decode GEMV and router logits in BF16 weren't reproducible | kernel test vs FP64 | [#233](https://github.com/opengfx1030/vllm-rdna/pull/233), merged |
| Top-k beyond 200K columns | The split path for ≥200,000 columns stored the absolute column twice, giving out-of-bounds indices | 202K needle retrieved; previously crashed or missed | upstream |
| RCCL all-gather corruption | With P2P off, `all_gather_into_tensor` returned about half the rows wrong, deterministically. That looked like "top-k tie instability". Fix: gather through host memory | 60/60 chunks set-exact, greedy texts byte-identical | host-memory collectives ([#235](https://github.com/opengfx1030/vllm-rdna/pull/235), draft) |
| DSpark drafter MoE alignment (V4.1) | The draft model's MoE aligned routes per rank instead of globally | reference texts after the fix (cand3) | `contrib/deepseek-v41` |
| Extensible KV cache vs indexer (V4.1, kernel 7.x) | On kernel 7.x the extensible KV cache caused page faults in the indexer during graph capture. Fix: disable it | boots clean, gates pass | launcher flag |
| Engram from NVMe (V4.1) | New backend, so it had to be proven equal | bit-exact reference texts, row byte checks | `contrib/deepseek-v41` |
| Rejected as not exact | Fused route combine; splitting experts across 4 cards (+3% c1, but c2/c4 text diverged) | failed gates, so not shipped | none |

## Supported quantizations

| Model | Quant | Status |
|---|---|---|
| V4 Flash | REAP K160 FP8 dense + MXFP4 experts | Validated (production) |
| V4 Flash | REAP K128, same format | Boots and serves; used for PR receipts. Not separately qualified for exactness |
| V4.1 Flash | GSQ-RCO IQ2_XS GGUF experts (IQ2_XXS / IQ2_XS / IQ2_S / IQ3_XXS tensors) + dense weights in safetensors | Validated (production) |
| V4.1 Flash | UD-IQ3_XXS (IQ3_XXS / IQ3_S / Q3_K / MXFP4 / IQ2 tensors) | Experimental. Lab kernels match gguf-py dequant bitwise with GEMV relative error ≤ 2.4e-7, but haven't been served end-to-end. Not in this release yet |
| V4.1 Flash | Native MXFP4 experts (~288 GB) | Not supported on 4x V620: does not fit VRAM + host RAM with the drafter |
| V4.1 Flash | IQ1_M, IQ2_XXS | Not in this fork (we ran them with llama.cpp only) |

## Engram (V4.1) configurations

V4.1's Engram memory is served from the **IQ4_NL GGUF table (110.6 GB)**. The table must be on **NVMe**. On SATA we measured only 1K to 2K random rows/s, which would add about 50 s per 2K-token prefill step.

| Mode | Where Engram rows live | Host RAM | Exact | Speed vs pinned | Status |
|---|---|---|---|---|---|
| Pinned | Whole table pinned in host RAM (~110 GB) | **≥ 240 GiB** (the launcher's threshold) | Yes | baseline | Validated |
| NVMe on demand | Rows read from NVMe per step into a small pinned buffer (2 GB) | ~110 GB less than pinned. Production runs this on a **224 GiB** host. The minimum was not measured | Yes | decode −4% to −6% | Validated (current production) |
| NVMe async prefetch | As above, overlapped with layer 0 | as above | Not confirmed (one run matched 12/16 reference texts) | not measured | Experimental |
| FP8 Engram (official, ~203 GB) | n/a | doesn't fit | n/a | n/a | Not supported |

The launcher picks Pinned or NVMe on demand from `MemTotal`.

## Host requirements

- 4x Radeon PRO V620 32 GB. Peer-to-peer is **off** (`NCCL_P2P_DISABLE=1`). On our hosts P2P triggers KFD eviction storms. Collectives go through host memory.
- Linux 6.8.0-147, or 7.3.4 booted with `amdgpu.ras_enable=0`.
- `amdgpu` `no_system_mem_limit=Y` (needs root, resets at reboot).
- `/dev/shm` with about 110 GB free (shared cold-expert pools, 4 x ~24.5 GiB, plus exchange buffers).
- Model weights can be on SATA. The Engram table must be on NVMe.

## Getting started

- **V4.1:** see [`contrib/deepseek-v41/README.md`](contrib/deepseek-v41/README.md). It covers building the kernels (CPU-only), making the hybrid model dir from the GGUF files, and `serve/serve_v41.sh`, which picks pinned or NVMe Engram from your RAM.
- **V4:** see the [reference branch notes](https://github.com/7mxy/vllm-rdna/tree/reference/dsv4-gfx1030-bf16-exact/docs/explore/dsv4-gfx1030-bf16-exact).

Reports and questions are welcome in this repository's issues.

## License

Apache 2.0, same as vLLM.
