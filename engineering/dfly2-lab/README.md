# kp_v41: DeepSeek V4.1 Flash IQ2_XS on 4x Radeon Pro V620 (gfx1030) with vLLM

Out-of-tree hooks and HIP kernels that run DeepSeek V4.1 Flash with GGUF IQ2 routed experts on
vLLM 0.34 (`opengfx1030/vllm-rdna`, branch `rdna_extras`, local branch `v41-iq2-034`, no commits on top).
Lab state, not a package: paths are hard-wired to this host (`/opt/deepseek-v41/archive`, `/opt/deepseek-v41/model-storage`) and every
feature is switched by an env var (see `arm0/serve_v41_iq_034.sh`).

## How it attaches to vLLM
`arm0/hook/sitecustomize.py` registers post-import hooks; each `kp_v41_*.py` patches one vLLM module when it
is imported. The vLLM tree itself is unmodified.

## Main pieces
- `kp_v41_iq.py`: routed experts read straight from the GGUF files by byte offset (manifest), kept in raw
  ggml IQ2 blocks; VRAM hot set + pinned-host cold set (UVA); decode LRU cache (`kp_v41_iqcache.py`);
  exact route exchange (`kp_v41_xchg.py`) and dynamic expert balancing over shared host pools (`kp_v41_epool.py`).
- `iq2port/kern/kp_iq.cu`: IQ2_XXS/XS/S expert GEMV/GEMM kernels (dequant ported from llama.cpp, MIT;
  bit-exact with ggml dequant). `iq2port/ggml-ref/` holds the referenced ggml headers.
- `gemv/kp_gemv.cu`: deterministic small-M GEMV (dense layers + MoE router), fixed summation order.
- `kp_v41_reduce.py`, `kp_v41_dmaar.py`, `kp_v41_gather.py`: deterministic host-shared-memory collectives
  (stock RCCL collectives are not used on this box).
- `kp_v41_engram_iq4.py`: Engram table from an IQ4_NL GGUF, pinned host, GPU dequant lookup.
- `idxk/`, `route/`, `mhc/`: indexer, routing and mHC kernels.
- `arm0/`: launcher, guarded GPU window harness (`window_tune.sh`), benches, PPL, reference capture/compare.
  Results: `arm0/bench-results.jsonl`; full log: `/opt/deepseek-v41/rebase-evidence/RUNLOG.md`.

## Best exact config (2026-11-25)
`IQ_LRU=16 GEMV_LIB=gemv/build/g4 GEMV_GATE=1` on top of the C7 base (see RUNLOG). Deterministic 10/10 vs
`ref-G3-gate.json`: c1 18.6, c2 25.3, c4 26.4 tok/s, prefill 443 (2K) / 407 (8.3K) tok/s, MAXLEN 16K.

Not included: build outputs (`**/build`, `*.so`), venvs, profiles, captures, logs, model files and benchmark
transcripts (`quality/**/*.eval`).
