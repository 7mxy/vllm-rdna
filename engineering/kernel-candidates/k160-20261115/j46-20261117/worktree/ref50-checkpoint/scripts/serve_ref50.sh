#!/usr/bin/env bash
# Ref50 strict native post-mHC — reproducible launch (DeepSeek-V4-Flash K160).
#
# This is the version-controlled copy of the recovered original launch command.
# It reconstructs the exact configuration that produced:
#   - 59K concurrent retrieval 2/2 in 366.008 s  (all_recovered=true)
#   - c1/c2/c4 = 9.249 / 16.126 / 30.244 aggregate tok/s
#   - PPL ~7.16-7.26
# on four Radeon Pro V620 (gfx1030), TP=4, PIECEWISE graphs, expert parallel.
#
# It is a thin wrapper over tools/rdna/serve_rdna.sh RECIPE=dsv4-flash with the
# overrides that turn the recipe baseline into the verified Ref50 config. See
# ../manifest.md for the verified-vs-inferred breakdown and the PRINT=1 capture
# at ../results/ref50-launch-dryrun.txt.
#
# Provenance: recovered from the live server logs + the worker-verification run
# (see ../results/). The one `env -u` override and every explicit assignment are
# preserved verbatim below. Recipe-derived values are applied by serve_rdna.sh
# from tools/rdna/recipes/dsv4-flash.env, so they are NOT repeated here; the full
# assembled block is captured in ../results/ref50-launch-dryrun.txt.
#
# Usage:
#   bash serve_ref50.sh            # launch (kills stale, tees to a NEW log)
#   PRINT=1 bash serve_ref50.sh    # assemble + print env/command, do not launch
set -uo pipefail

TREE=/opt/deepseek-v41/archive/framework-src/vllm-rdna-v031
cd "$TREE" || exit 1

R714=/opt/deepseek-v41/archive/rocm/rocm/core-7.14
MODEL=/opt/deepseek-v41/model-storage/models/DeepSeek-V4-Flash-0731-REAP-K160
EXT="$TREE/vllm/_rocm_C.abi3.so"

# Requirement 1: the installed extension MUST be the Ref50 strict-post build.
EXPECTED_SHA=112f1a03c63a459694418d2251d85554b91300680d35cdab7a4b9cee04801041
actual=$(sha256sum "$EXT" 2>/dev/null | awk '{print $1}')
if [[ "${PRINT:-0}" != "1" && "$actual" != "$EXPECTED_SHA" ]]; then
    printf 'ERROR: installed extension SHA-256 mismatch.\n' >&2
    printf '  expected %s\n  actual   %s\n' "$EXPECTED_SHA" "$actual" >&2
    printf 'Refuse to launch. Rebuild the strict native post-mHC extension first.\n' >&2
    exit 1
fi

# ---------------------------------------------------------------------------
# Requirement 6: ALWAYS write to a NEW run-specific log; REFUSE to overwrite an
# existing one (protects prior evidence). Override with LOG=... for a dry-run,
# but a launch still refuses if that path already exists.
# ---------------------------------------------------------------------------
if [[ "${PRINT:-0}" == "1" ]]; then
    LOG=${LOG:-/tmp/ref50-launch-dryrun.txt}
else
    RUN_ID="ref50-strict-native-post-piecewise-$(date -u +%Y%m%dT%H%M%SZ)"
    LOG_DIR=${LOG_DIR:-/opt/deepseek-v41/host/w4a8_runs/dsv4-k160-bf16-trace}
    mkdir -p "$LOG_DIR" || exit 1
    LOG=${LOG:-"$LOG_DIR/$RUN_ID.log"}
fi

if [[ -e "$LOG" ]]; then
    printf 'ERROR: refusing to overwrite existing evidence at:\n' >&2
    printf '  %s\n' "$LOG" >&2
    printf 'Pick a fresh path with LOG=... or LOG_DIR=...\n' >&2
    exit 1
fi

# ---------------------------------------------------------------------------
# The recovered launch command. Precedence in serve_rdna.sh:
#   recipe defaults < caller environment < trailing KEY=value arguments.
# Requirement 3: the single `env -u` override is preserved verbatim, and every
# explicit assignment (VENV + ROCM_*) plus every Ref50 VLLM_* override is listed
# below. Recipe-derived values (FLASH_ATTENTION_TRITON_AMD_ENABLE, OMP_NUM_THREADS,
# NCCL_P2P_LEVEL, ...) are applied by serve_rdna.sh from the recipe and are NOT
# repeated here; see ../results/ref50-launch-dryrun.txt for the full block.
# ---------------------------------------------------------------------------
env -u VLLM_RDNA_AR \
  VENV="$TREE/.venv" \
  ROCM_SDK_ROOT="$R714" ROCM_HOME="$R714" ROCM_PATH="$R714" HIP_PATH="$R714" HIP_ROOT_DIR="$R714" \
  bash tools/rdna/serve_rdna.sh \
    RECIPE=dsv4-flash \
    MODEL="$MODEL" \
    PORT=18320 DTYPE=bfloat16 MAXLEN=65536 SEQS=4 MAXBAT=512 KV=4000000000 GMEM=0.95 \
    COMPILATION_CONFIG='{"cudagraph_mode":"PIECEWISE","cudagraph_capture_sizes":[1,2,4]}' \
    FEATURES="language-model-only skip-mm-profiling trust-remote-code expert-parallel" \
    EXTRA_ARGS="--kv-cache-dtype fp8" \
    VLLM_RDNA_AR=0 \
    VLLM_DSV4_MHC_POST_STRICT_FP32=1 \
    VLLM_DSV4_WO_B_FP32_REDUCE=1 \
    VLLM_DSV4_WO_B_DETERMINISTIC_GATHER=1 \
    VLLM_DSV4_WO_B_EAGER_REDUCE=1 \
    VLLM_RDNA_FORCE_FP16=0 \
    NCCL_P2P_DISABLE=1 \
    VLLM_RDNA2_MOE_FP8_DOT=1 \
    VLLM_DSV4_GENERIC_DENSE_BF16_FAST=1 \
    VLLM_DSV4_WO_A_BF16_FAST=1 \
    VLLM_DSV4_SHARED_EXPERT_BF16_FAST=1 \
    VLLM_RDNA2_MOE_BF16_REFERENCE=0 \
    VLLM_RDNA2_DENSE_BF16_REFERENCE=0 \
    VLLM_DSV4_GENERIC_DENSE_BF16_REFERENCE=0 \
    VLLM_DSV4_SHARED_EXPERT_BF16_REFERENCE=0 \
    VLLM_DSV4_BF16_REFERENCE_ACTIVATION=0 \
    VLLM_DSV4_BF16_REFERENCE_INPUT_PROJ=0 \
    2>&1 | tee "$LOG"
