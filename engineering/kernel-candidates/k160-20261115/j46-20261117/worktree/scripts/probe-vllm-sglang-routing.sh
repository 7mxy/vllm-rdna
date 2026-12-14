#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PROFILE_ENV="${PROFILE_ENV:-${ROOT}/configs/gfx1030-generic-rdna2.env}"

if [ -f "${PROFILE_ENV}" ]; then
  set -a
  # shellcheck disable=SC1090
  source "${PROFILE_ENV}"
  set +a
fi

cat <<'EOF'
V620-safe routing intent
------------------------
vLLM:
  Prefer first:   --attention-backend ROCM_ATTN
  Fallback:       --attention-backend TRITON_ATTN
  Disable AITER:  VLLM_ROCM_USE_AITER=0
                  VLLM_ROCM_USE_AITER_RMSNORM=0
                  VLLM_ROCM_USE_AITER_MOE=0

SGLang:
  Generic first:  --attention-backend triton
  DSV4 probe:     --attention-backend dsv4
  Avoid first:    --attention-backend aiter

This script does not load a model. It only inspects installed Python packages
and prints backend/source signals.

EOF
echo "profile_env: ${PROFILE_ENV}"
echo

python_bin="${PYTHON:-python3}"

"$python_bin" - <<'PY'
import importlib
import os
import sys
from pathlib import Path


def show(title, value):
    print(f"{title}: {value}")


def import_or_none(name):
    try:
        return importlib.import_module(name)
    except Exception as exc:
        show(f"{name}.import", f"failed: {type(exc).__name__}: {exc}")
        return None


show("python", sys.executable)
show("HSA_OVERRIDE_GFX_VERSION", os.getenv("HSA_OVERRIDE_GFX_VERSION", ""))
show("GPU_ARCHS", os.getenv("GPU_ARCHS", ""))
show("PYTORCH_ROCM_ARCH", os.getenv("PYTORCH_ROCM_ARCH", ""))
show("TORCH_ROCM_ARCH", os.getenv("TORCH_ROCM_ARCH", ""))
show("VLLM_ROCM_USE_AITER", os.getenv("VLLM_ROCM_USE_AITER", ""))
show("VLLM_ATTENTION_BACKEND", os.getenv("VLLM_ATTENTION_BACKEND", ""))
show("SGLANG_ATTENTION_BACKEND", os.getenv("SGLANG_ATTENTION_BACKEND", ""))

torch = import_or_none("torch")
if torch is not None:
    show("torch.version", getattr(torch, "__version__", "unknown"))
    show("torch.version.hip", getattr(getattr(torch, "version", None), "hip", None))
    try:
        show("torch.cuda.is_available", torch.cuda.is_available())
        show("torch.cuda.device_count", torch.cuda.device_count())
        for idx in range(torch.cuda.device_count()):
            show(f"torch.cuda.device[{idx}]", torch.cuda.get_device_name(idx))
    except Exception as exc:
        show("torch.cuda.inspect", f"failed: {type(exc).__name__}: {exc}")

vllm = import_or_none("vllm")
if vllm is not None:
    show("vllm.version", getattr(vllm, "__version__", "unknown"))
    rocm = import_or_none("vllm.platforms.rocm")
    if rocm is not None:
        for name in (
            "on_gfx1x",
            "on_cdna",
            "flash_attn_triton_available",
            "use_rocm_custom_paged_attention",
        ):
            obj = getattr(rocm, name, None)
            show(f"vllm.platforms.rocm.{name}", "present" if obj else "missing")
        try:
            import torch

            allowed = rocm.use_rocm_custom_paged_attention(
                torch.float16,
                128,
                16,
                8,
                96 * 1024,
                0,
                "auto",
            )
            show("vllm.custom_paged_attn_probe_gfx_current", allowed)
        except Exception as exc:
            show(
                "vllm.custom_paged_attn_probe_gfx_current",
                f"failed: {type(exc).__name__}: {exc}",
            )

sglang = import_or_none("sglang")
if sglang is not None:
    show("sglang.version", getattr(sglang, "__version__", "unknown"))
    registry = import_or_none("sglang.srt.layers.attention.attention_registry")
    if registry is not None:
        for name in ("create_triton_backend", "create_dsv4_backend", "create_aiter_backend"):
            show(f"sglang.attention_registry.{name}", "present" if hasattr(registry, name) else "missing")
    aiter_utils = import_or_none("sglang.srt.layers.attention.aiter_utils")
    if aiter_utils is not None:
        for name in ("mha_batch_prefill_func", "pa_decode_gluon"):
            show(f"sglang.aiter_utils.{name}", "present" if getattr(aiter_utils, name, None) else "missing")

aiter = import_or_none("aiter")
if aiter is not None:
    show("aiter.path", Path(getattr(aiter, "__file__", "")).as_posix())
    for name in ("add", "flash_attn_func", "paged_attention_common", "rms_norm", "silu_and_mul"):
        show(f"aiter.{name}", "present" if hasattr(aiter, name) else "missing")

print()
print("Recommended next real smoke:")
print("  vLLM:   VLLM_ROCM_USE_AITER=0 ... vllm serve ... --attention-backend ROCM_ATTN")
print("  SGLang: python3 -m sglang.launch_server ... --attention-backend triton")
print("  DSV4:   python3 -m sglang.launch_server ... --attention-backend dsv4")
PY
