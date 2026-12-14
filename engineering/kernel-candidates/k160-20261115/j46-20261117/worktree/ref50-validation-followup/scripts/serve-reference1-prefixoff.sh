#!/usr/bin/env bash
# Ref50 VALIDATION launcher (2026-10-20). Reproduces the checkpoint config but
# restores the HISTORICAL MoE flag trio that produced the successful 59K run:
#   VLLM_RDNA2_MOE_BF16_REFERENCE=1
#   VLLM_RDNA2_MOE_BF16_FAST=1        (added; the reconstruction omitted it)
#   VLLM_RDNA2_MOE_FP8_DOT=1
# Everything else is identical to the committed Ref50 launcher. Logs go ONLY to
# this validation directory and refuse to overwrite existing evidence.
set -uo pipefail

# Capture the script's own directory BEFORE cd'ing into the tree, so VALDIR is
# stable regardless of where the launcher is invoked from.
VALDIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)

TREE=/opt/deepseek-v41/archive/framework-src/vllm-rdna-v031
cd "$TREE" || exit 1

R714=/opt/deepseek-v41/archive/rocm/rocm/core-7.14
MODEL=/opt/deepseek-v41/model-storage/models/DeepSeek-V4-Flash-0731-REAP-K160
EXT="$TREE/vllm/_rocm_C.abi3.so"

PROBE_DIR="$VALDIR/probe"

# Requirement: installed extension MUST be the Ref50 strict-post build.
EXPECTED_SHA=112f1a03c63a459694418d2251d85554b91300680d35cdab7a4b9cee04801041
actual=$(sha256sum "$EXT" 2>/dev/null | awk '{print $1}')
if [[ "${PRINT:-0}" != "1" && "$actual" != "$EXPECTED_SHA" ]]; then
    printf 'ERROR: installed extension SHA-256 mismatch.\n' >&2
    printf '  expected %s\n  actual   %s\n' "$EXPECTED_SHA" "$actual" >&2
    exit 1
fi

# Always write to a NEW run-specific log inside this validation dir; refuse to overwrite.
if [[ "${PRINT:-0}" == "1" ]]; then
    LOG=${LOG:-"$VALDIR/ref50-validate-dryrun.txt"}
else
    RUN_ID="ref50-validate-$(date -u +%Y%m%dT%H%M%SZ)"
    mkdir -p "$VALDIR" || exit 1
    LOG=${LOG:-"$VALDIR/$RUN_ID.log"}
fi

if [[ -e "$LOG" ]]; then
    printf 'ERROR: refusing to overwrite existing evidence at:\n  %s\n' "$LOG" >&2
    exit 1
fi

# Instrumentation: put the isolated MoE-flag probe on PYTHONPATH for every process.
export PYTHONPATH="$PROBE_DIR${PYTHONPATH:+:$PYTHONPATH}"
# Where the probe writes its once-per-process line (into this validation dir).
export REF50_MOE_PROBE_FILE="$VALDIR/moe-flag-probe.txt"

env -u VLLM_RDNA_AR \
  VENV="$TREE/.venv" \
  ROCM_SDK_ROOT="$R714" ROCM_HOME="$R714" ROCM_PATH="$R714" HIP_PATH="$R714" HIP_ROOT_DIR="$R714" \
  bash tools/rdna/serve_rdna.sh \
    RECIPE=dsv4-flash \
    MODEL="$MODEL" \
    PORT=18320 DTYPE=bfloat16 MAXLEN=65536 SEQS=4 MAXBAT=512 KV=4000000000 GMEM=0.95 \
    COMPILATION_CONFIG='{"cudagraph_mode":"PIECEWISE","cudagraph_capture_sizes":[1,2,4]}' \
    FEATURES="language-model-only skip-mm-profiling trust-remote-code expert-parallel" \
    EXTRA_ARGS="--kv-cache-dtype fp8 --no-enable-prefix-caching" \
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
    VLLM_RDNA2_MOE_BF16_REFERENCE=1 \
    VLLM_RDNA2_MOE_BF16_FAST=1 \
    VLLM_RDNA2_DENSE_BF16_REFERENCE=0 \
    VLLM_DSV4_GENERIC_DENSE_BF16_REFERENCE=0 \
    VLLM_DSV4_SHARED_EXPERT_BF16_REFERENCE=0 \
    VLLM_DSV4_BF16_REFERENCE_ACTIVATION=0 \
    VLLM_DSV4_BF16_REFERENCE_INPUT_PROJ=0 \
    2>&1 | tee "$LOG"
