import json
from pathlib import Path


ROOT = Path("/usr/local/lib/python3.12/dist-packages/gridbook")
ENV = 'os.getenv("GRIDBOOK_EXPERIMENTAL_TP", "0") == "1"'


def patch(path: Path, replacements: list[tuple[str, str]]) -> None:
    text = path.read_text()
    for old, new in replacements:
        if new in text:
            continue
        if old not in text:
            raise SystemExit(f"target block not found in {path}: {old[:120]!r}")
        text = text.replace(old, new, 1)
    path.write_text(text)


patch(
    ROOT / "config.py",
    [
        (
            """        if world_size != 1:
            raise ValueError(
                "Gridbook currently supports tensor-parallel size 1 only; "
                f"the live vLLM worker reports TP={world_size}"
            )
        self._tp_world_size = world_size
""",
            """        if world_size != 1 and not os.getenv("GRIDBOOK_EXPERIMENTAL_TP", "0") == "1":
            raise ValueError(
                "Gridbook currently supports tensor-parallel size 1 only; "
                f"the live vLLM worker reports TP={world_size}"
            )
        if world_size != 1:
            print(
                "[gridbook-rdna2-probe] GRIDBOOK_EXPERIMENTAL_TP=1: "
                f"allowing unsupported TP={world_size}",
                flush=True,
            )
        self._tp_world_size = world_size
""",
        )
    ],
)

fp8 = ROOT / "fp8_source_w8a16.py"
text = fp8.read_text()
if "import os\n" not in text:
    text = text.replace("from typing import Optional\n\nimport torch\n", "from typing import Optional\n\nimport os\n\nimport torch\n", 1)
fp8.write_text(text)
patch(
    fp8,
    [
        (
            """                if geometry != qualified:
                    raise ValueError(
                        "source-FP8 W8A16 BMM is qualified only for grouped "
                        "geometry G=8, N=1024, K=4096, TP=1; got "
                        f"G={groups}, N={rows}, K={k}, TP={tp_size}")
            elif tp_size != _DSV4_RELEASE_TP:
                raise ValueError(
                    "source-FP8 W8A16 dense serving is release-gated only "
                    f"for TP=1; got TP={tp_size}")
""",
            """                if geometry != qualified and not os.getenv("GRIDBOOK_EXPERIMENTAL_TP", "0") == "1":
                    raise ValueError(
                        "source-FP8 W8A16 BMM is qualified only for grouped "
                        "geometry G=8, N=1024, K=4096, TP=1; got "
                        f"G={groups}, N={rows}, K={k}, TP={tp_size}")
                elif geometry != qualified:
                    print(
                        "[gridbook-rdna2-probe] allowing unsupported "
                        f"source-FP8 BMM geometry G={groups}, N={rows}, "
                        f"K={k}, TP={tp_size}",
                        flush=True,
                    )
            elif tp_size != _DSV4_RELEASE_TP and not os.getenv("GRIDBOOK_EXPERIMENTAL_TP", "0") == "1":
                raise ValueError(
                    "source-FP8 W8A16 dense serving is release-gated only "
                    f"for TP=1; got TP={tp_size}")
            elif tp_size != _DSV4_RELEASE_TP:
                print(
                    "[gridbook-rdna2-probe] allowing unsupported "
                    f"source-FP8 dense TP={tp_size}",
                    flush=True,
                )
""",
        )
    ],
)

mxfp = ROOT / "mxfp8_dense_lane.py"
text = mxfp.read_text()
if "import os\n" not in text:
    text = text.replace("from typing import Optional\n\nimport torch\n", "from typing import Optional\n\nimport os\n\nimport torch\n", 1)
mxfp.write_text(text)
patch(
    mxfp,
    [
        (
            """                if int(getattr(layer, "tp_size", 1)) != 1:
                    raise ValueError("MXFP8 BMM is audited only for TP=1")
""",
            """                tp_size = int(getattr(layer, "tp_size", 1))
                if tp_size != 1 and not os.getenv("GRIDBOOK_EXPERIMENTAL_TP", "0") == "1":
                    raise ValueError("MXFP8 BMM is audited only for TP=1")
                if tp_size != 1:
                    print(
                        "[gridbook-rdna2-probe] allowing unsupported "
                        f"MXFP8 BMM TP={tp_size}",
                        flush=True,
                    )
""",
        )
    ],
)

patch(
    ROOT / "cuda_ext.py",
    [
        (
            """def _gencode_flag(capability: tuple[int, int], *, accelerated: bool) -> str:
    \"\"\"The one ``-gencode`` nvcc flag that pins a build to a single target.\"\"\"
    arch, code = _arch_target(capability, accelerated=accelerated)
    return f"-gencode=arch={arch},code={code}"
""",
            """def _gencode_flag(capability: tuple[int, int], *, accelerated: bool) -> str:
    \"\"\"The one ``-gencode`` nvcc flag that pins a build to a single target.\"\"\"
    if os.getenv("GRIDBOOK_EXPERIMENTAL_TP", "0") == "1" and os.path.isdir("/opt/rocm"):
        arch, _code = _arch_target(capability, accelerated=False)
        return f"-DGRIDBOOK_HIP_TARGET_{arch}=1"
    arch, code = _arch_target(capability, accelerated=accelerated)
    return f"-gencode=arch={arch},code={code}"
""",
        ),
        (
            """def fp8_source_w8a16_buildable(capability) -> bool:
    \"\"\"Whether raw-resident source-FP8 W8A16 is audited for ``capability``.\"\"\"
    return tuple(capability) in _FP8_SOURCE_W8A16_CAPABILITIES
""",
            """def fp8_source_w8a16_buildable(capability) -> bool:
    \"\"\"Whether raw-resident source-FP8 W8A16 is audited for ``capability``.\"\"\"
    if os.getenv("GRIDBOOK_EXPERIMENTAL_TP", "0") == "1" and tuple(capability) == (10, 3):
        print(
            "[gridbook-rdna2-probe] allowing unsupported source-FP8 "
            "W8A16 buildability for gfx1030",
            flush=True,
        )
        return True
    return tuple(capability) in _FP8_SOURCE_W8A16_CAPABILITIES
""",
        )
    ],
)

patch(
    ROOT / "cuda_ext.py",
    [
        (
            """        mod = cpp_extension.load(
            name=module_name,
            sources=[os.path.join(src_dir, "fp8_source_w8a16.cu")],
            extra_include_paths=[src_dir],
            extra_cuda_cflags=[
                "-O3", _gencode_flag(cc, accelerated=False),
            ],
            build_directory=build_dir,
            verbose=False)
""",
            """        mod = cpp_extension.load(
            name=module_name,
            sources=[os.path.join(src_dir, "fp8_source_w8a16.cu")],
            extra_include_paths=[src_dir],
            extra_cuda_cflags=(
                ["-O3"]
                if (
                    os.getenv("GRIDBOOK_EXPERIMENTAL_TP", "0") == "1"
                    and getattr(torch.version, "hip", None)
                )
                else ["-O3", _gencode_flag(cc, accelerated=False)]
            ),
            build_directory=build_dir,
            verbose=False)
""",
        )
    ],
)

patch(
    ROOT / "cuda_ext.py",
    [
        (
            """    raise FileNotFoundError("no bundled CUTLASS under vllm/third_party")
""",
            """    if os.getenv("GRIDBOOK_EXPERIMENTAL_TP", "0") == "1":
        import site

        roots = list(site.getsitepackages())
        roots.append(os.path.join(
            sys.prefix,
            "lib",
            f"python{sys.version_info.major}.{sys.version_info.minor}",
            "dist-packages",
        ))
        for root in dict.fromkeys(roots):
            tilelang_cutlass = os.path.join(
                root,
                "tilelang",
                "3rdparty",
                "cutlass",
                "include",
            )
            if os.path.isfile(os.path.join(
                    tilelang_cutlass, "cutlass", "cutlass.h")):
                print(
                    "[gridbook-rdna2-probe] using TileLang CUTLASS include "
                    f"{tilelang_cutlass!r}",
                    flush=True,
                )
                return tilelang_cutlass
    raise FileNotFoundError("no bundled CUTLASS under vllm/third_party")
""",
        ),
        (
            """
_bf16_grouped = None
""",
            """

def _gridbook_cuda_cccl_include_paths() -> list[str]:
    if not (
        os.getenv("GRIDBOOK_EXPERIMENTAL_TP", "0") == "1"
        and os.path.isdir("/opt/rocm")
    ):
        return []
    shim = "/opt/gridbook-cuda-std-shim"
    if os.path.isfile(os.path.join(shim, "cuda", "std", "utility")):
        return [shim]
    return []


_bf16_grouped = None
""",
        ),
        (
            """def require_bf16_grouped_ext(operation: str = "this operation"):
    \"\"\"Return the native CUTLASS BF16 grouped extension or fail closed.\"\"\"
    ext = get_bf16_grouped_ext()
    if ext is None:
        raise NativeKernelUnavailableError(
            f"{operation} requires Gridbook's native CUTLASS grouped BF16 "
            "extension (cb_bf16_grouped_gemm.cu), but it is unavailable. "
            "Gridbook does not fall back to Triton, torch._grouped_mm, "
            f"F.linear, or cuBLAS. To enable the native path: {_NVCC_HINT}.")
    return ext
""",
            """class _GridbookTorchBF16GroupedFallback:
    \"\"\"Slow ROCm bring-up fallback for the GridBook grouped BF16 bridge.\"\"\"

    __name__ = "gridbook_torch_bf16_grouped_fallback"

    @staticmethod
    def _mm(a, weights, expert_ends, expert_start=0):
        import torch

        ends = expert_ends.detach().to(device="cpu", dtype=torch.int64).tolist()
        start_idx = int(expert_start)
        lo = 0 if start_idx == 0 else int(ends[start_idx - 1])
        pieces = []
        for local_e in range(int(weights.shape[0])):
            end_idx = start_idx + local_e
            if end_idx >= len(ends):
                break
            hi = int(ends[end_idx])
            chunk = a[lo:hi]
            if int(chunk.shape[0]) == 0:
                pieces.append(a.new_empty((0, int(weights.shape[1]))))
            else:
                mm = torch.matmul(
                    chunk.to(torch.float16),
                    weights[local_e].to(torch.float16).transpose(-1, -2),
                ).to(a.dtype)
                pieces.append(mm)
            lo = hi
        if pieces:
            return torch.cat(pieces, dim=0)
        return a.new_empty((0, int(weights.shape[1])))

    def cb_bf16_grouped_mm(self, a, weights, expert_ends, expert_start=0):
        return self._mm(a, weights, expert_ends, expert_start)

    def cb_bf16_grouped_mm_out(self, output, a, weights, expert_ends,
                               expert_start=0):
        output.copy_(self._mm(a, weights, expert_ends, expert_start))


_gridbook_torch_bf16_grouped_fallback = _GridbookTorchBF16GroupedFallback()


def require_bf16_grouped_ext(operation: str = "this operation"):
    \"\"\"Return the native CUTLASS BF16 grouped extension or fail closed.\"\"\"
    ext = get_bf16_grouped_ext()
    if ext is None and os.getenv("GRIDBOOK_EXPERIMENTAL_TP", "0") == "1":
        print(
            "[gridbook-rdna2-probe] using slow torch fallback for "
            f"{operation}",
            flush=True,
        )
        return _gridbook_torch_bf16_grouped_fallback
    if ext is None:
        raise NativeKernelUnavailableError(
            f"{operation} requires Gridbook's native CUTLASS grouped BF16 "
            "extension (cb_bf16_grouped_gemm.cu), but it is unavailable. "
            "Gridbook does not fall back to Triton, torch._grouped_mm, "
            f"F.linear, or cuBLAS. To enable the native path: {_NVCC_HINT}.")
    return ext
""",
        ),
        (
            """def get_bf16_grouped_ext():
    \"\"\"Load Gridbook's native CUTLASS grouped BF16 bridge.

    This is the quality-preserving prefill backend for a BF16 activation QDQ
    and a bit-exact BF16 FP4-CB-v2 weight expansion. Capability probes may
    inspect the ``None`` result; production calls use
    :func:`require_bf16_grouped_ext` and fail closed.
    \"\"\"
    if _bf16_grouped_tried:
        return _bf16_grouped
    with _bf16_grouped_lock:
        if _bf16_grouped_tried:
            return _bf16_grouped
        return _load_bf16_grouped_ext_locked()
""",
            """def _gridbook_rdna2_skip_cutlass_bf16_grouped() -> bool:
    if os.getenv("GRIDBOOK_EXPERIMENTAL_TP", "0") != "1":
        return False
    if not os.path.isdir("/opt/rocm"):
        return False
    try:
        import torch
        if getattr(torch.version, "hip", None) and torch.cuda.is_available():
            return torch.cuda.get_device_capability() == (10, 3)
    except Exception:
        pass
    targets = {
        part.strip()
        for name in ("PYTORCH_ROCM_ARCH", "GPU_TARGETS")
        for part in os.getenv(name, "").replace(";", ",").split(",")
    }
    return "gfx1030" in targets


def get_bf16_grouped_ext():
    \"\"\"Load Gridbook's native CUTLASS grouped BF16 bridge.

    This is the quality-preserving prefill backend for a BF16 activation QDQ
    and a bit-exact BF16 FP4-CB-v2 weight expansion. Capability probes may
    inspect the ``None`` result; production calls use
    :func:`require_bf16_grouped_ext` and fail closed.
    \"\"\"
    if _gridbook_rdna2_skip_cutlass_bf16_grouped():
        print(
            "[gridbook-rdna2-probe] bypassing CUTLASS grouped BF16 JIT on "
            "ROCm/gfx1030; using slow torch fallback",
            flush=True,
        )
        return _gridbook_torch_bf16_grouped_fallback
    if _bf16_grouped_tried:
        return _bf16_grouped
    with _bf16_grouped_lock:
        if _bf16_grouped_tried:
            return _bf16_grouped
        return _load_bf16_grouped_ext_locked()
""",
        ),
        (
            """    flags = ["-O3", "--expt-relaxed-constexpr"]
    if sm120_lane:
        flags.append(f"-D{_BF16_GROUPED_SM120_DEFINE}=1")
""",
            """    flags = ["-O3"]
    if not (
        os.getenv("GRIDBOOK_EXPERIMENTAL_TP", "0") == "1"
        and getattr(torch.version, "hip", None)
    ):
        flags.append("--expt-relaxed-constexpr")
    if sm120_lane:
        flags.append(f"-D{_BF16_GROUPED_SM120_DEFINE}=1")
""",
        ),
        (
            """        extra_include_paths=[cut_inc, util_inc, src_dir],
""",
            """        extra_include_paths=[
            cut_inc, util_inc, src_dir, *_gridbook_cuda_cccl_include_paths()
        ],
""",
        ),
        (
            """    flags.append(_gencode_flag(capability, accelerated=sm120_lane))
    mod = cpp_extension.load(
""",
            """    if not (
        os.getenv("GRIDBOOK_EXPERIMENTAL_TP", "0") == "1"
        and getattr(torch.version, "hip", None)
    ):
        flags.append(_gencode_flag(capability, accelerated=sm120_lane))
    mod = cpp_extension.load(
""",
        ),
    ],
)

cutlass_bf16 = Path(
    "/usr/local/lib/python3.12/dist-packages/tilelang/3rdparty/"
    "cutlass/include/cutlass/bfloat16.h"
)
if cutlass_bf16.exists():
    patch(
        cutlass_bf16,
        [
            (
                """    __nv_bfloat16_raw raw(x);
    std::memcpy(&storage, &raw.x, sizeof(storage));
""",
                """    #if defined(__HIP_PLATFORM_AMD__)
    __hip_bfloat16_raw raw(x);
    #else
    __nv_bfloat16_raw raw(x);
    #endif
    std::memcpy(&storage, &raw.x, sizeof(storage));
""",
            )
        ],
    )

cutlass_complex = Path(
    "/usr/local/lib/python3.12/dist-packages/tilelang/3rdparty/"
    "cutlass/include/cutlass/complex.h"
)
if cutlass_complex.exists():
    patch(
        cutlass_complex,
        [
            (
                """#include <cuComplex.h>

#include <cuda_fp16.h>
""",
                """#include <cuComplex.h>
#if defined(__HIP_PLATFORM_AMD__) && !defined(GRIDBOOK_CUDA_COMPLEX_ALIASES)
#define GRIDBOOK_CUDA_COMPLEX_ALIASES
using cuFloatComplex = hipFloatComplex;
using cuDoubleComplex = hipDoubleComplex;
#define make_cuFloatComplex make_hipFloatComplex
#define make_cuDoubleComplex make_hipDoubleComplex
#define cuCrealf hipCrealf
#define cuCimagf hipCimagf
#define cuCreal hipCreal
#define cuCimag hipCimag
#endif

#include <cuda_fp16.h>
""",
            )
        ],
    )

shim_std = Path("/opt/gridbook-cuda-std-shim/cuda/std")
shim_std.mkdir(parents=True, exist_ok=True)
for header in (
    "cassert",
    "cstddef",
    "cstdint",
    "limits",
    "tuple",
    "type_traits",
    "utility",
    "version",
):
    (shim_std / header).write_text(
        "#pragma once\n"
        f"#include <{header}>\n"
        "#ifndef GRIDBOOK_CUDA_STD_ALIAS\n"
        "#define GRIDBOOK_CUDA_STD_ALIAS\n"
        "namespace cuda { namespace std = ::std; }\n"
        "#endif\n"
    )

mhc_path = Path(
    "/usr/local/lib/python3.12/dist-packages/"
    "vllm/model_executor/layers/mhc.py"
)
text = mhc_path.read_text()
if "import os\n" not in text:
    text = text.replace("import torch\n", "import os\n\nimport torch\n", 1)
mhc_path.write_text(text)
patch(
    mhc_path,
    [
        (
            """def _has_tilelang_mhc() -> bool:
    if not has_tilelang():
        return False
    if current_platform.is_cuda():
        return True
    if current_platform.is_rocm():
        from vllm.platforms.rocm import on_gfx942

        # TileLang MHC currently produces incorrect results on gfx942. Keep
        # gfx942 on the existing torch/triton fallbacks until that path is fixed.
        return not on_gfx942()
    return False


HAS_TILELANG_MHC = _has_tilelang_mhc()
HAS_AITER_MHC = is_aiter_found_and_supported()
""",
            """def _gridbook_rdna2_disable_mhc_tilelang() -> bool:
    if os.getenv("GRIDBOOK_EXPERIMENTAL_TP", "0") != "1":
        return False
    if not current_platform.is_rocm():
        return False
    try:
        if torch.cuda.is_available() and torch.cuda.get_device_capability(0) == (10, 3):
            print(
                "[gridbook-rdna2-probe] disabling TileLang/AITER MHC on gfx1030; "
                "rocWMMA rejects RDNA2",
                flush=True,
            )
            return True
    except Exception:
        pass
    targets = {
        part.strip()
        for name in ("PYTORCH_ROCM_ARCH", "GPU_TARGETS")
        for part in os.getenv(name, "").replace(";", ",").split(",")
    }
    return "gfx1030" in targets


def _has_tilelang_mhc() -> bool:
    if _gridbook_rdna2_disable_mhc_tilelang():
        return False
    if not has_tilelang():
        return False
    if current_platform.is_cuda():
        return True
    if current_platform.is_rocm():
        from vllm.platforms.rocm import on_gfx942

        # TileLang MHC currently produces incorrect results on gfx942. Keep
        # gfx942 on the existing torch/triton fallbacks until that path is fixed.
        return not on_gfx942()
    return False


HAS_TILELANG_MHC = _has_tilelang_mhc()
HAS_AITER_MHC = (
    False
    if _gridbook_rdna2_disable_mhc_tilelang()
    else is_aiter_found_and_supported()
)
""",
        )
    ],
)

src = ROOT / "source_passthrough.py"
text = src.read_text()
if "import os\n" not in text:
    text = text.replace("from typing import Any, Callable, Mapping, NamedTuple\n", "from typing import Any, Callable, Mapping, NamedTuple\n\nimport os\n", 1)
src.write_text(text)
patch(
    src,
    [
        (
            """    if tuple(capability) not in fmt.audited_capabilities:
        raise SourcePassthroughError(
            f"source-passthrough unit {prefix!r} declares {fmt.id!r}, which "
            f"Gridbook has audited only on {audited}; this device reports "
            f"sm_{capability[0]}{capability[1]}. The native backend a format "
            f"resolves to is device-dependent, so an unaudited device is "
            f"UNKNOWN rather than assumed-good. Audit this device and extend "
            f"audited_capabilities in gridbook/source_passthrough.py."
        )
""",
            """    if tuple(capability) not in fmt.audited_capabilities:
        if os.getenv("GRIDBOOK_EXPERIMENTAL_TP", "0") == "1" and tuple(capability) == (10, 3):
            print(
                "[gridbook-rdna2-probe] allowing unaudited "
                f"source-passthrough {fmt.id!r} on sm_103 for {prefix!r}",
                flush=True,
            )
            return
        raise SourcePassthroughError(
            f"source-passthrough unit {prefix!r} declares {fmt.id!r}, which "
            f"Gridbook has audited only on {audited}; this device reports "
            f"sm_{capability[0]}{capability[1]}. The native backend a format "
            f"resolves to is device-dependent, so an unaudited device is "
            f"UNKNOWN rather than assumed-good. Audit this device and extend "
            f"audited_capabilities in gridbook/source_passthrough.py."
        )
""",
        )
    ],
)

fp8_src = ROOT / "csrc" / "fp8_source_w8a16.cu"
patch(
    fp8_src,
    [
        (
            """#include <cuda_fp8.h>
""",
            """#if !defined(__HIP_PLATFORM_AMD__)
#include <cuda_fp8.h>
#endif
""",
        ),
        (
            """constexpr int kBlock = 128;
constexpr int kMaxM = 8;
""",
            """constexpr int kBlock = 128;
constexpr int kMaxM = 8;
#if defined(__HIP_PLATFORM_AMD__)
constexpr unsigned long long kWarpMask = 0xffffffffffffffffull;
#else
constexpr unsigned int kWarpMask = 0xffffffffu;
#endif
""",
        ),
        (
            """__device__ __forceinline__ float bf16_to_f32(uint16_t bits) {
  __nv_bfloat16_raw raw;
  raw.x = bits;
  return __bfloat162float(__nv_bfloat16(raw));
}

__device__ __forceinline__ uint16_t f32_to_bf16_rn(float value) {
  return __bfloat16_as_ushort(__float2bfloat16_rn(value));
}
""",
            """__device__ __forceinline__ float bf16_to_f32(uint16_t bits) {
#if defined(__HIP_PLATFORM_AMD__)
  __hip_bfloat16_raw raw;
  raw.x = bits;
  return __bfloat162float(__hip_bfloat16(raw));
#else
  __nv_bfloat16_raw raw;
  raw.x = bits;
  return __bfloat162float(__nv_bfloat16(raw));
#endif
}

__device__ __forceinline__ uint16_t f32_to_bf16_rn(float value) {
#if defined(__HIP_PLATFORM_AMD__)
  return __bfloat16_as_ushort(__float2bfloat16(value));
#else
  return __bfloat16_as_ushort(__float2bfloat16_rn(value));
#endif
}
""",
        ),
        (
            """__device__ __forceinline__ float e4m3_to_f32(uint8_t bits) {
  return __half2float(
      __nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t)bits, __NV_E4M3));
}
""",
            """__device__ __forceinline__ float e4m3_to_f32(uint8_t bits) {
#if defined(__HIP_PLATFORM_AMD__)
  const int sign = (bits & 0x80u) ? -1 : 1;
  const int exp = (bits >> 3) & 0x0fu;
  const int mant = bits & 0x07u;
  if (exp == 0) {
    return sign * ldexpf(float(mant), -9);
  }
  if (exp == 0x0f && mant == 0x07) {
    return __int_as_float(0x7f800001);
  }
  return sign * ldexpf(1.0f + float(mant) * 0.125f, exp - 7);
#else
  return __half2float(
      __nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t)bits, __NV_E4M3));
#endif
}
""",
        ),
        (
            """      value += __shfl_down_sync(0xffffffffu, value, offset);
""",
            """      value += __shfl_down_sync(kWarpMask, value, offset);
""",
        ),
        (
            """        value += __shfl_down_sync(0xffffffffu, value, offset);
""",
            """        value += __shfl_down_sync(kWarpMask, value, offset);
""",
        ),
    ],
)

cb_gemv_src = ROOT / "csrc" / "cb_gemv.cu"
patch(
    cb_gemv_src,
    [
        (
            """#include <cuda_fp8.h>
""",
            """#if !defined(__HIP_PLATFORM_AMD__)
#include <cuda_fp8.h>
#endif
""",
        ),
        (
            """constexpr float kInvFp8Max = 1.0f / 448.0f;
""",
            """constexpr float kInvFp8Max = 1.0f / 448.0f;
#if defined(__HIP_PLATFORM_AMD__)
constexpr unsigned long long kWarpMask = 0xffffffffffffffffull;
#else
constexpr unsigned int kWarpMask = 0xffffffffu;
#endif
""",
        ),
        (
            """DEVINL float bf16_to_f32(uint16_t v) {
  __nv_bfloat16_raw r;
  r.x = v;
  return __bfloat162float(__nv_bfloat16(r));
}

DEVINL uint16_t f32_to_bf16_rn(float v) {
  return __bfloat16_as_ushort(__float2bfloat16_rn(v));
}
""",
            """DEVINL float bf16_to_f32(uint16_t v) {
#if defined(__HIP_PLATFORM_AMD__)
  __hip_bfloat16_raw r;
  r.x = v;
  return __bfloat162float(__hip_bfloat16(r));
#else
  __nv_bfloat16_raw r;
  r.x = v;
  return __bfloat162float(__nv_bfloat16(r));
#endif
}

DEVINL uint16_t f32_to_bf16_rn(float v) {
#if defined(__HIP_PLATFORM_AMD__)
  return __bfloat16_as_ushort(__float2bfloat16(v));
#else
  return __bfloat16_as_ushort(__float2bfloat16_rn(v));
#endif
}

template <typename T>
DEVINL T gridbook_ldcs(const T* ptr) {
#if defined(__HIP_PLATFORM_AMD__)
  return *ptr;
#else
  return __ldcs(ptr);
#endif
}
""",
        ),
        (
            """    __nv_fp8_storage_t f8 = (__nv_fp8_storage_t)f32_to_e4m3_c10(q);
    float dq = __half2float(__nv_cvt_fp8_to_halfraw(f8, __NV_E4M3));
""",
            """    uint8_t f8 = f32_to_e4m3_c10(q);
    float dq = e4m3_to_f32(f8);
""",
        ),
        (
            """DEVINL float e4m3_to_f32(uint8_t b) {
  return __half2float(
      __nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t)b, __NV_E4M3));
}
""",
            """DEVINL float e4m3_to_f32(uint8_t b) {
#if defined(__HIP_PLATFORM_AMD__)
  const int sign = (b & 0x80u) ? -1 : 1;
  const int exp = (b >> 3) & 0x0fu;
  const int mant = b & 0x07u;
  if (exp == 0) {
    return sign * ldexpf(float(mant), -9);
  }
  if (exp == 0x0f && mant == 0x07) {
    return __int_as_float(0x7f800001);
  }
  return sign * ldexpf(1.0f + float(mant) * 0.125f, exp - 7);
#else
  return __half2float(
      __nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t)b, __NV_E4M3));
#endif
}
""",
        ),
        (
            """  __nv_bfloat16 acc = __float2bfloat16_rn(0.0f);
""",
            """#if defined(__HIP_PLATFORM_AMD__)
  __hip_bfloat16 acc = __float2bfloat16(0.0f);
#else
  __nv_bfloat16 acc = __float2bfloat16_rn(0.0f);
#endif
""",
        ),
        (
            """    const __nv_bfloat16 vb = __float2bfloat16_rn(v);
""",
            """#if defined(__HIP_PLATFORM_AMD__)
    const __hip_bfloat16 vb = __float2bfloat16(v);
#else
    const __nv_bfloat16 vb = __float2bfloat16_rn(v);
#endif
""",
        ),
    ],
)
text = cb_gemv_src.read_text()
text = text.replace(
    """  result |= static_cast<uint8_t>(sign >> 24);
  return result;
}

// ---------------------------------------------------------------------------
// Fused per-token fp8 dynamic QDQ (bit-exact mirror of
""",
    """  result |= static_cast<uint8_t>(sign >> 24);
  return result;
}

DEVINL float e4m3_to_f32(uint8_t b);

// ---------------------------------------------------------------------------
// Fused per-token fp8 dynamic QDQ (bit-exact mirror of
""",
)
text = text.replace("__ldcs(", "gridbook_ldcs(")
text = text.replace("__shfl_down_sync(0xffffffffu,", "__shfl_down_sync(kWarpMask,")
text = text.replace("__shfl_xor_sync(0xffffffffu,", "__shfl_xor_sync(kWarpMask,")
cb_gemv_src.write_text(text)

native_cutlass = ROOT / "native_cutlass.py"
text = native_cutlass.read_text()
if "import os\n" not in text:
    text = text.replace("from pathlib import Path\n", "from pathlib import Path\nimport os\n", 1)
native_cutlass.write_text(text)
patch(
    native_cutlass,
    [
        (
            """    if missing:
        raise NativeKernelUnavailableError(
            f"{context}: pinned vLLM ABI is missing native operators: "
            f"{', '.join(missing)}")
""",
            """    if missing:
        if (
            os.getenv("GRIDBOOK_EXPERIMENTAL_TP", "0") == "1"
            and missing == ["cutlass_scaled_mm"]
        ):
            print(
                "[gridbook-rdna2-probe] allowing missing cutlass_scaled_mm "
                f"for {context}; dense FP8 prefill will use slow torch fallback",
                flush=True,
            )
            return
        raise NativeKernelUnavailableError(
            f"{context}: pinned vLLM ABI is missing native operators: "
            f"{', '.join(missing)}")
""",
        ),
        (
            """    out = torch.empty((a.shape[0], b.shape[1]), dtype=out_dtype,
                      device=a.device)
    torch.ops._C.cutlass_scaled_mm(
        out, a, b, scale_a, scale_b, None)
    return out
""",
            """    op = getattr(torch.ops._C, "cutlass_scaled_mm", None)
    if not callable(op) and os.getenv("GRIDBOOK_EXPERIMENTAL_TP", "0") == "1":
        print(
            "[gridbook-rdna2-probe] using slow torch fallback for "
            "native_cutlass_scaled_mm",
            flush=True,
        )
        a_f16 = a.to(torch.float16) * scale_a.to(torch.float16)
        b_f16 = b.to(torch.float16) * scale_b.reshape(1, -1).to(torch.float16)
        return torch.matmul(a_f16, b_f16).to(out_dtype)
    out = torch.empty((a.shape[0], b.shape[1]), dtype=out_dtype,
                      device=a.device)
    torch.ops._C.cutlass_scaled_mm(
        out, a, b, scale_a, scale_b, None)
    return out
""",
        ),
    ],
)

ops_path = ROOT / "ops.py"
text = ops_path.read_text()
if "import os\n" not in text:
    text = text.replace("from __future__ import annotations\n\n", "from __future__ import annotations\n\nimport os\n", 1)
ops_path.write_text(text)
patch(
    ops_path,
    [
        (
            """@torch.library.custom_op("prismaquant::cb_expand_fp4_v2",
                         mutates_args=())
def cb_expand_fp4_v2(qw_flat: torch.Tensor, cb_flat: torch.Tensor,
                     compose: torch.Tensor, row0: int, nrows: int, K: int,
                     k_bits: int, type_size: int) -> torch.Tensor:
    \"\"\"Native FP4-v2 product-codebook expansion into a BF16 transient.\"\"\"
    from .cuda_ext import require_ext_v2
    return require_ext_v2("FP4-CB v2 transient expansion").cb_expand_v2(
        qw_flat, cb_flat, compose, row0, nrows, K, k_bits, type_size)
""",
            """def _torch_cb_expand_fp4_v2_fallback(
    qw_flat: torch.Tensor,
    cb_flat: torch.Tensor,
    compose: torch.Tensor,
    row0: int,
    nrows: int,
    K: int,
    k_bits: int,
    type_size: int,
) -> torch.Tensor:
    \"\"\"Slow bring-up decoder for FP4-v2 product CB rows on gfx1030.\"\"\"
    if K % 256:
        raise ValueError(f"FP4-v2 fallback requires K multiple of 256, got {K}")
    if not (0 < k_bits <= 24) or type_size != 4 * k_bits + 9:
        raise ValueError(
            "FP4-v2 fallback expects product rows with "
            f"type_size=4*k_bits+9, got k_bits={k_bits}, type_size={type_size}")
    row_bytes = (K // 256) * type_size
    rows_total = int(qw_flat.numel()) // row_bytes
    raw = qw_flat.detach().to(device="cpu", dtype=torch.uint8).view(
        rows_total, row_bytes)
    cb = cb_flat.detach().to(device="cpu", dtype=torch.float32)
    comp = compose.detach().to(device="cpu", dtype=torch.float32).view(256, 16)
    out = torch.empty((int(nrows), int(K)), dtype=torch.float32)

    w0 = (int(k_bits) + 1) // 2
    w1 = int(k_bits) // 2
    m0 = (1 << w0) - 1
    m1 = (1 << w1) - 1
    e1 = 4 * (1 << w0)
    code_mask = (1 << int(k_bits)) - 1
    scale_off = 4 * int(k_bits)
    n_sb = int(K) // 256

    for rlocal in range(int(nrows)):
        row = raw[int(row0) + rlocal]
        for s in range(n_sb):
            base = s * int(type_size)
            super_e = int(row[base + scale_off].item())
            for lane in range(32):
                bitpos = lane * int(k_bits)
                b0 = bitpos >> 3
                sh = bitpos & 7
                word = 0
                for i in range(8):
                    idx = base + b0 + i
                    if idx < base + int(type_size):
                        word |= int(row[idx].item()) << (8 * i)
                code = (word >> sh) & code_mask
                grp = lane >> 1
                sub_byte = int(row[base + scale_off + 1 + (grp >> 1)].item())
                code16 = (sub_byte >> ((grp & 1) * 4)) & 0x0F
                sc = float(comp[super_e, code16].item())
                i0 = code & m0
                i1 = (code >> w0) & m1
                dst = s * 256 + lane * 8
                out[rlocal, dst:dst + 4] = cb[i0 * 4:i0 * 4 + 4] * sc
                out[rlocal, dst + 4:dst + 8] = cb[e1 + i1 * 4:e1 + i1 * 4 + 4] * sc

    print(
        "[gridbook-rdna2-probe] using slow CPU/Torch fallback for "
        f"cb_expand_fp4_v2 rows={int(nrows)} K={int(K)}",
        flush=True,
    )
    return out.to(device=qw_flat.device, dtype=torch.bfloat16)


@torch.library.custom_op("prismaquant::cb_expand_fp4_v2",
                         mutates_args=())
def cb_expand_fp4_v2(qw_flat: torch.Tensor, cb_flat: torch.Tensor,
                     compose: torch.Tensor, row0: int, nrows: int, K: int,
                     k_bits: int, type_size: int) -> torch.Tensor:
    \"\"\"Native FP4-v2 product-codebook expansion into a BF16 transient.\"\"\"
    from .cuda_ext import get_ext_v2, require_ext_v2
    ext = get_ext_v2()
    if ext is not None:
        return ext.cb_expand_v2(
            qw_flat, cb_flat, compose, row0, nrows, K, k_bits, type_size)
    if os.getenv("GRIDBOOK_EXPERIMENTAL_TP", "0") == "1":
        return _torch_cb_expand_fp4_v2_fallback(
            qw_flat, cb_flat, compose, row0, nrows, K, k_bits, type_size)
    return require_ext_v2("FP4-CB v2 transient expansion").cb_expand_v2(
        qw_flat, cb_flat, compose, row0, nrows, K, k_bits, type_size)
""",
        ),
    ],
)

patch(
    ROOT / "cuda_ext.py",
    [
        (
            """def require_fp4_v2_expander(operation: str = "this operation", *, device=None):
    \"\"\"Return and device-attest the required FP4-v2 quality expander.
""",
            """def require_fp4_v2_expander(operation: str = "this operation", *, device=None):
    \"\"\"Return and device-attest the required FP4-v2 quality expander.
""",
        ),
        (
            """    ext = require_ext_v2(operation)
""",
            """    ext = get_ext_v2()
    if ext is None and os.getenv("GRIDBOOK_EXPERIMENTAL_TP", "0") == "1":
        print(
            "[gridbook-rdna2-probe] allowing missing FP4-v2 expander "
            f"for {operation}; expansion will use slow torch fallback",
            flush=True,
        )
        return None
    if ext is None:
        ext = require_ext_v2(operation)
""",
        ),
    ],
)

contract_path = ROOT / "runtime_contract.json"
contract = json.loads(contract_path.read_text())
modules = contract["producer_profiles"]["top_level_loader_modules"]
amd_model = "vllm.models.deepseek_v4.amd.model"
if amd_model not in modules:
    modules.append(amd_model)
    contract_path.write_text(json.dumps(contract, indent=2) + "\n")

amd_path = Path("/usr/local/lib/python3.12/dist-packages/vllm/models/deepseek_v4/amd/model.py")
text = amd_path.read_text()
if "import os\n" not in text:
    text = text.replace("import typing\n", "import os\nimport typing\n", 1)
amd_path.write_text(text)
patch(
    amd_path,
    [
        (
            """        params_dict = dict(self.named_parameters())
        loaded_params: set[str] = set()
""",
            """        params_dict = dict(self.named_parameters())
        loaded_params: set[str] = set()

        def _gridbook_scale_alias(mapped_name: str) -> str:
            if (
                os.getenv("GRIDBOOK_EXPERIMENTAL_TP", "0") == "1"
                and mapped_name not in params_dict
                and mapped_name.endswith(".weight_scale_inv")
            ):
                alt = mapped_name[: -len("_inv")]
                if alt in params_dict:
                    print(
                        "[gridbook-rdna2-probe] remapping absent "
                        f"{mapped_name!r} to GridBook param {alt!r}",
                        flush=True,
                    )
                    return alt
            return mapped_name
""",
        ),
        (
            """                param = params_dict[name]
                weight_loader = param.weight_loader
""",
            """                name = _gridbook_scale_alias(name)
                param = params_dict[name]
                weight_loader = param.weight_loader
""",
        ),
        (
            """                    param = params_dict[name]
                    weight_loader = getattr(
""",
            """                    name = _gridbook_scale_alias(name)
                    param = params_dict[name]
                    weight_loader = getattr(
""",
        ),
        (
            """                    for mapping in expert_mapping:
                        param_name, weight_name, expert_id, expert_shard_id = mapping
""",
            """                    name_mapped = None
                    for mapping in expert_mapping:
                        param_name, weight_name, expert_id, expert_shard_id = mapping
""",
        ),
        (
            """                    loaded_params.add(name_mapped)
                    continue
                elif "attn_sink" in name:
""",
            """                    if name_mapped is not None:
                        loaded_params.add(name_mapped)
                    elif os.getenv("GRIDBOOK_EXPERIMENTAL_TP", "0") == "1":
                        print(
                            "[gridbook-rdna2-probe] skipping unmatched "
                            f"expert tensor delegated to AMD loader: {name!r}",
                            flush=True,
                        )
                    else:
                        raise RuntimeError(
                            "DeepSeek AMD expert tensor did not match any "
                            f"expert loader mapping: {name!r}"
                        )
                    continue
                elif "attn_sink" in name:
""",
        ),
    ],
)

for rel in ("config.py", "fp8_source_w8a16.py", "mxfp8_dense_lane.py", "cuda_ext.py", "source_passthrough.py"):
    if "GRIDBOOK_EXPERIMENTAL_TP" not in (ROOT / rel).read_text():
        raise SystemExit(f"GRIDBOOK_EXPERIMENTAL_TP missing from {rel}")
if "gridbook-rdna2-probe" not in amd_path.read_text():
    raise SystemExit("GridBook AMD DeepSeek probe patch missing")

moe_top = ROOT / "moe_toplevel_loader.py"
patch(
    moe_top,
    [
        (
            """    def stage(self, name: str, weight: torch.Tensor
              ) -> tuple[str, ...] | None:
""",
            """    @staticmethod
    def _gridbook_tp_slice(name: str, param_name: str, param: torch.Tensor,
                           weight: torch.Tensor) -> torch.Tensor:
        if os.getenv("GRIDBOOK_EXPERIMENTAL_TP", "0") != "1":
            return weight
        if weight.ndim < 1 or param.ndim != weight.ndim:
            return weight
        if tuple(weight.shape[1:]) != tuple(param.shape[1:]):
            return weight
        local = int(param.shape[0])
        total = int(weight.shape[0])
        if local <= 0 or total <= local or total % local != 0:
            return weight
        try:
            from vllm.distributed import get_tp_group
            tp_rank = int(get_tp_group().rank_in_group)
        except Exception:
            tp_rank = int(torch.distributed.get_rank())
        start = tp_rank * local
        end = start + local
        if end > total:
            return weight
        print(
            "[gridbook-rdna2-probe] slicing mixed TP tensor "
            f"{name!r} -> {param_name!r}: rows {start}:{end} of {total}",
            flush=True,
        )
        return weight.narrow(0, start, local).contiguous()

    def stage(self, name: str, weight: torch.Tensor
              ) -> tuple[str, ...] | None:
""",
        ),
        (
            """        if tuple(param.shape) != tuple(weight.shape):
            raise ValueError(
                f"mixed fused tensor {name!r} -> {param_name!r}: checkpoint "
                f"shape {tuple(weight.shape)} != parameter shape "
                f"{tuple(param.shape)}")
        pending[param_name] = (name, weight)
""",
            """        incoming_weight = weight
        if tuple(param.shape) != tuple(incoming_weight.shape):
            incoming_weight = self._gridbook_tp_slice(
                name, param_name, param, incoming_weight)
        if tuple(param.shape) != tuple(incoming_weight.shape):
            raise ValueError(
                f"mixed fused tensor {name!r} -> {param_name!r}: checkpoint "
                f"shape {tuple(weight.shape)} != parameter shape "
                f"{tuple(param.shape)}")
        pending[param_name] = (name, incoming_weight)
""",
        ),
        (
            """        mixed_transactions = _MixedFusedTransactions(params_dict)
        loaded: set[str] = set()
        def _passthrough():
""",
            """        mixed_transactions = _MixedFusedTransactions(params_dict)
        loaded: set[str] = set()

        def _gridbook_ep_slice(name, mapped, param, weight):
            if os.getenv("GRIDBOOK_EXPERIMENTAL_TP", "0") != "1":
                return weight
            if weight.ndim < 1 or param.ndim != weight.ndim:
                return weight
            if tuple(weight.shape[1:]) != tuple(param.shape[1:]):
                return weight
            local = int(param.shape[0])
            total = int(weight.shape[0])
            if local <= 0 or total <= local or total % local != 0:
                return weight
            try:
                from vllm.distributed import get_ep_group
                ep_rank = int(get_ep_group().rank_in_group)
            except Exception:
                ep_rank = int(torch.distributed.get_rank())
            start = ep_rank * local
            end = start + local
            if end > total:
                return weight
            print(
                "[gridbook-rdna2-probe] slicing stacked CB expert "
                f"{name!r} -> {mapped!r}: rows {start}:{end} of {total}",
                flush=True,
            )
            return weight.narrow(0, start, local).contiguous()

        def _passthrough():
""",
        ),
        (
            """                    if tuple(param.shape) != tuple(w.shape):
                        raise ValueError(
                            f"prismaquant CB expert '{name}' -> '{mapped}': "
                            f"checkpoint shape {tuple(w.shape)} != param "
                            f"shape {tuple(param.shape)} — stacked "
                            "(E, out, bytes) contract violated")
                    incoming = w.to(param.dtype)
""",
            """                    incoming_src = w
                    if tuple(param.shape) != tuple(incoming_src.shape):
                        incoming_src = _gridbook_ep_slice(
                            name, mapped, param, incoming_src)
                    if tuple(param.shape) != tuple(incoming_src.shape):
                        raise ValueError(
                            f"prismaquant CB expert '{name}' -> '{mapped}': "
                            f"checkpoint shape {tuple(w.shape)} != param "
                            f"shape {tuple(param.shape)} — stacked "
                            "(E, out, bytes) contract violated")
                    incoming = incoming_src.to(param.dtype)
""",
        ),
    ],
)

print("patched GridBook experimental TP/gfx1030 probe guards")
