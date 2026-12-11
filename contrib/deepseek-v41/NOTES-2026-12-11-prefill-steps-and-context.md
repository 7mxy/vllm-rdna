# DeepSeek V4.1 Flash on 4x V620: 4K vs 8K prefill steps, context, and the indexer budget (2026-12-11)

Setup: IQ2_XS hybrid checkpoint, vLLM 0.34 + this contrib runtime, TP4/EP4, low-RAM mode (Engram rows read from
NVMe, cold experts in a 25 GB host pool), DSpark-3 speculative decoding, PIECEWISE graphs, prefix caching
(retention interval 2048). All numbers below are exact runs (bit-identical text and logprobs against the
reference) unless stated. Decode is tok/s, prefill is prompt tok/s on a cold prompt.

## Summary

* **4K prefill steps** (`--max-num-batched-tokens 4096`, long-prefill threshold 4096) are the default. They leave
  room for a 450K-token max context (KV pool about 519K tokens).
* **8K steps** need roughly 1 GiB more activation memory per GPU. At GPU util 0.96 with 49 hot experts they do
  not fit even at 131K. To make 131K fit, you need GPU util 0.97, 47 hot experts and a 26 GB host expert pool.
  256K and 300K do not fit at all.
* Where 8K steps do fit, prefill is about +4% at 32K and about +13% at a 67K cold prompt. Decode is 2-7% slower
  because two fewer experts stay on the GPU. That is not worth giving up 450K -> 131K for general serving.
* **Indexer budget.** Set `VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=128`; the default is 512. The sparse-attention
  indexer builds a [rows x context] fp32 score table during prefill, chunked by rows under this budget. vLLM's
  startup memory profiling does not see that table. With 512 MiB, long prompts on a tight card OOM'd mid-request,
  for example 4K steps at 300K max length and 8K steps at 131K. 128 MiB removes the OOM at the same speed. Top-k is
  per row, so the output stays bitwise identical.

## Measurements

| config | max ctx | KV pool | pf 2K | pf 8K | pf 32K | 67K cold | c1 | c2 (overlap) |
|---|---|---|---|---|---|---|---|---|
| 4K steps, util .96, hot 49, indexer 512 (prod before) | 450K | 519K | 404 | 522 | 509 | - | 32.1 / 32.4 | 49.5 |
| 4K steps, util .96, hot 49, indexer 128 | 450K | 519K | 397 | 531 | 514 | - | 32.0 / 31.8 | 47.4 |
| 4K steps, 300K max length, indexer 512 | 300K | - | OOM mid-test | | | 405 t/s (166 s) | | |
| 8K steps, util .97, hot 47, pool 26 GB, indexer 128 | 131K | 240K | 392 | 522 | 528 | 458 t/s (147 s) | 31.2 / 31.8 | 45.8 |

c1/c2 run-to-run noise on one build is about +-1.5 tok/s.

Fit checks with 8K steps (vLLM "available KV cache memory" after profiling; note it varies by about 0.3-0.6 GiB
between boots):

| max ctx | util | hot | available | needed |
|---|---|---|---|---|
| 450K | .96 | 49 | -0.06 GiB | - |
| 300K | .96 | 49 | 0.23 GiB | 0.96 GiB |
| 256K | .96 | 49 | -0.46 GiB | - |
| 131K | .97 | 49 | 0.50 GiB | 0.66 GiB |
| 131K | .97 | 47 (pool 26 GB) | 1.22 GiB | fits |
| 256K | .97 | 47 (pool 26 GB) | 0.57 GiB | 0.88 GiB |

Fewer hot experts moves more experts to the host pool. At 47 hot, a 25 GB pool comes up 64 MB short, so use 26 GB.

## Other levers measured today

* `kernels/gred/kp_gred_fused.cu` (`DSV4_KP_GRED_FUSED=1`): the host-memory all-reduce in 2 kernels instead of
  4, with last-block election via an atomic counter. Use the agent-scope fence. A system-scope fence per block made
  prefill 10% slower. Exact.
* `DSV4_KP_IQ_NOZERO_UP=1`: the MoE gate/up buffers use `torch.empty`; only the local-route prefix is read. Exact.
* `kernels/mhc/kp_mhc.cu` `KP_MHC_SPLIT4=1` (T<=8): mHC pre-mix with one thread per (t, j, vt), 16 loads in
  flight, and a parallel epilogue. 47 -> 28 us per call, bitwise.
* Bundle of the three: c1 30.7 -> 32.1-32.4, c2 overlap 46 -> 49.5, prefill unchanged, exact.
* Cold-expert int8 activation GEMV (`DSV4_KP_FAST_COLD_INT8=1`, not exact by design): slower than the exact bundle
  in low-RAM mode (c1 30.4/31.1, c2 45.9). Not recommended here.
* P2P all-reduce at 450K: does not fit (-0.54 GiB KV).
* `runtime/kp_v41_optrace.py` (`DSV4_KP_OPTRACE=...`): per-op time attribution with a TorchDispatchMode, for
  finding the next decode lever.

## Update: indexer prefill workspace cap (`DSV4_KP_IDX_WS_MULT`)

A startup memory profile (torch allocator history of vLLM's profile run, rank 0) showed the largest single reservation
at 4K steps / 450K is the sparse indexer's prefill K-gather workspace: 907 MiB per GPU. `get_max_prefill_buffer_size`
sizes it as max_model_len x (576*2//132) x factor, which is about 16x the max context in tokens at factor 2. A step only
ever gathers one chunk's context, and the chunk splitter already uses the same bound. `DSV4_KP_IDX_WS_MULT=2` sizes it
as 2x max_model_len instead (`vllm/v1/attention/backends/mla/indexer.py`). It must be >= 1 so one full-length sequence fits.

| config (4K steps, 450K, util .96, hot 49, indexer logits 128 MiB) | KV available | KV pool | pf 32K | 67K cold | c1 | c2 (overlap) |
|---|---|---|---|---|---|---|
| default workspace | 1.13 GiB | 519K tok | 514 | 164.6 s | 32.0 / 31.8 | 47.4 |
| `DSV4_KP_IDX_WS_MULT=2` | 1.58 GiB | 728K tok | 525 | 151.7 s | 31.6 / 32.0 | 47.0 |

Exact: 4/4 parity texts, long-prompt logprobs bitwise, prefix-cache hits identical, tool calls pass.

With the cap, 8K steps also fit at the full 450K (hot 47, util .97, pool 26 GB; KV pool 533K). They are still not
worth it: 67K cold 148.0 s (+2.5%), pf 32K 520, c1 30.5/30.9 (-3.5%), c2 44.9 (-4.5%), and 195K fewer KV tokens.
4K steps + the workspace cap is the recommended config.
