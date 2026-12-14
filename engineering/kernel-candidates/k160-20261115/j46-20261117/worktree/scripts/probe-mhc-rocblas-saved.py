"""Standalone saved-tensor GEMM replay; never imports vLLM or its extension.

Export with the existing torch environment, then replay the same NPZ with either
torch or a complete, isolated ROCm installation using the rocBLAS C ABI.
"""

import argparse
import ctypes as ct
import hashlib
import json
import os
from pathlib import Path
import re
import time

import numpy as np


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def mappings():
    paths = sorted({line.split()[-1] for line in Path("/proc/self/maps").read_text().splitlines()
                    if "/" in line and any(s in line for s in
                        ("librocblas", "libhipblas", "libamdhip", "libhsa-runtime", "Tensile"))})
    return [{"path": p, "sha256": sha(p)} for p in paths if Path(p).is_file()]


def bf16_rounded(values):
    """Independent FP64 round-to-nearest-even to BF16, avoiding double rounding."""
    values = np.asarray(values, dtype=np.float64)
    exponent = np.frexp(np.abs(values))[1]
    step = np.exp2(np.maximum(exponent - 8, -133).astype(np.float64))
    rounded = np.rint(values / step) * step
    return np.where(np.abs(rounded) >= np.exp2(128.0), np.copysign(np.inf, rounded), rounded)


def export(args):
    import torch
    from safetensors import safe_open

    t = torch.load(args.residual, map_location="cpu", weights_only=True)
    if not isinstance(t, torch.Tensor) or t.shape != (51, 4, 4096):
        raise ValueError("Requires actual saved [51,4,4096] residual")
    if not torch.isfinite(t).all() or not torch.equal(t, t.bfloat16().float()):
        raise ValueError("Saved residual must be finite and losslessly BF16 representable")
    index = json.loads((args.model / "model.safetensors.index.json").read_text())["weight_map"]
    name = f"layers.{args.layer}.hc_{args.branch}_fn"
    with safe_open(args.model / index[name], framework="pt", device="cpu") as f:
        original_weight = f.get_tensor(name)
        w = original_weight.float().contiguous()
    x = t.bfloat16().reshape(51, 16384).float().numpy().copy()
    weight = w.numpy().copy()
    reference = x.astype(np.float64) @ weight.astype(np.float64).T
    metadata = {
        "residual_path": str(args.residual.resolve()), "residual_sha256": sha(args.residual),
        "weight_name": name, "weight_checkpoint_dtype": str(original_weight.dtype),
        "x_shape": list(x.shape), "x_stride_elements": [16384, 1],
        "weight_shape": list(weight.shape), "weight_stride_elements": [16384, 1],
        "rhs_shape": [16384, 24], "rhs_stride_elements": [1, 16384],
        "dtype": "float32", "residual_compute_dtype": "bfloat16",
        "x_bytes_sha256": hashlib.sha256(x.tobytes()).hexdigest(),
        "weight_bytes_sha256": hashlib.sha256(weight.tobytes()).hexdigest(),
        "reference": "CPU NumPy float64 matmul of exact effective FP32 values",
        "numpy_version": np.__version__, "torch_export_version": torch.__version__,
    }
    with args.output.open("xb") as f:
        np.savez(f, x=x, weight=weight, reference=reference, metadata=json.dumps(metadata))
    print(json.dumps(metadata), flush=True)


def bind(lib, name, types, result=ct.c_int):
    f = getattr(lib, name)
    f.argtypes, f.restype = types, result
    return f


def checked(f, *args):
    status = f(*args)
    if status != 0:
        raise RuntimeError(f"{f.__name__}: status={status}")


def direct_backend(args, x, weight):
    """No torch import: HIP/rocBLAS must come from one selected installation."""
    root = args.rocm_root.resolve()
    search_paths = os.environ.get("LD_LIBRARY_PATH", "").split(":")
    if any(not p or not Path(p).resolve().is_relative_to(root) for p in search_paths):
        raise RuntimeError("Direct replay requires LD_LIBRARY_PATH containing only selected ROCm-root paths")
    if os.environ.get("LD_PRELOAD"):
        raise RuntimeError("Direct replay refuses LD_PRELOAD")
    hip = ct.CDLL(str(root / "lib/libamdhip64.so"), mode=ct.RTLD_GLOBAL)
    blas = ct.CDLL(str(root / "lib/librocblas.so"), mode=ct.RTLD_GLOBAL)
    for record in mappings():
        if not Path(record["path"]).resolve().is_relative_to(root):
            raise RuntimeError(f"Mixed ROCm stack rejected: {record['path']}")
    tensile_path = os.environ.get("ROCBLAS_TENSILE_LIBPATH")
    if tensile_path and not Path(tensile_path).resolve().is_relative_to(root):
        raise RuntimeError("External ROCBLAS_TENSILE_LIBPATH rejected")
    ptr, ip = ct.c_void_p, ct.POINTER(ct.c_int)
    malloc = bind(hip, "hipMalloc", [ct.POINTER(ptr), ct.c_size_t])
    free = bind(hip, "hipFree", [ptr])
    memcpy = bind(hip, "hipMemcpy", [ptr, ptr, ct.c_size_t, ct.c_int])
    sync = bind(hip, "hipDeviceSynchronize", [])
    checked(bind(hip, "hipSetDevice", [ct.c_int]), args.device)
    device_name, pci_bus = ct.create_string_buffer(256), ct.create_string_buffer(64)
    checked(bind(hip, "hipDeviceGetName", [ct.c_char_p, ct.c_int, ct.c_int]), device_name, 256, args.device)
    checked(bind(hip, "hipDeviceGetPCIBusId", [ct.c_char_p, ct.c_int, ct.c_int]), pci_bus, 64, args.device)
    hv = ct.c_int()
    checked(bind(hip, "hipRuntimeGetVersion", [ip]), ct.byref(hv))
    handle = ptr()
    checked(bind(blas, "rocblas_create_handle", [ct.POINTER(ptr)]), ct.byref(handle))
    destroy = bind(blas, "rocblas_destroy_handle", [ptr])
    mode = ct.c_int()
    get_mode = bind(blas, "rocblas_get_atomics_mode", [ptr, ip])
    checked(get_mode, handle, ct.byref(mode))
    initial_mode = mode.value
    if args.atomics != "default":
        value = {"prohibited": 0, "allowed": 1}[args.atomics]
        checked(bind(blas, "rocblas_set_atomics_mode", [ptr, ct.c_int]), handle, value)
    checked(get_mode, handle, ct.byref(mode))
    version = ct.create_string_buffer(256)
    checked(bind(blas, "rocblas_get_version_string", [ct.c_char_p, ct.c_size_t]), version, 256)
    arrays = [weight, x, np.empty((51, 24), dtype=np.float32)]
    buffers = []
    try:
        for a in arrays:
            p = ptr()
            checked(malloc, ct.byref(p), a.nbytes)
            buffers.append(p)
        for a, p in zip(arrays[:2], buffers[:2]):
            checked(memcpy, p, a.ctypes.data, a.nbytes, 1)
        gemm = bind(blas, "rocblas_sgemm", [ptr, ct.c_int, ct.c_int, ct.c_int,
                    ct.c_int, ct.c_int, ptr, ptr, ct.c_int, ptr, ct.c_int, ptr, ptr, ct.c_int])
        alpha, beta = ct.c_float(1), ct.c_float(0)
        common_types = [ptr, ct.c_int, ct.c_int, ct.c_int, ct.c_int, ct.c_int,
                        ptr, ptr, ct.c_int, ct.c_int, ptr, ct.c_int, ct.c_int,
                        ptr, ptr, ct.c_int, ct.c_int, ptr, ct.c_int, ct.c_int, ct.c_int]
        common_args = (handle, 112, 111, 24, 51, 16384, ct.byref(alpha), buffers[0],
                       151, 16384, buffers[1], 151, 16384, ct.byref(beta), buffers[2],
                       151, 24, buffers[2], 151, 24, 151)
        solutions = None
        if args.enumerate_solutions:
            get_solutions = bind(blas, "rocblas_gemm_ex_get_solutions",
                                 common_types + [ct.c_int, ct.c_uint32, ip, ip])
            size = ct.c_int()
            checked(get_solutions, *common_args, 0, 0, None, ct.byref(size))
            if not 0 <= size.value <= 10000:
                raise RuntimeError(f"Unexpected solution inventory size {size.value}")
            indices = (ct.c_int * size.value)()
            checked(get_solutions, *common_args, 0, 0, indices, ct.byref(size))
            solutions = list(indices)[:size.value]
        gemm_ex = None
        if args.solution_index is not None:
            gemm_ex = bind(blas, "rocblas_gemm_ex",
                           common_types + [ct.c_int, ct.c_int, ct.c_uint32])

        def invoke():
            # C_col[24,51] = transpose(fn_col[16384,24]) @ x_col[16384,51]
            if gemm_ex is not None:
                checked(gemm_ex, *common_args, 1, args.solution_index, 0)
            else:
                checked(gemm, handle, 112, 111, 24, 51, 16384, ct.byref(alpha), buffers[0],
                        16384, buffers[1], 16384, ct.byref(beta), buffers[2], 24)

        def fetch():
            checked(memcpy, arrays[2].ctypes.data, buffers[2], arrays[2].nbytes, 2)
            return arrays[2].copy()

        def synchronize():
            checked(sync)

        def close():
            for p in buffers:
                checked(free, p)
            checked(destroy, handle)

        info = {"hip_runtime_version": hv.value, "rocblas_version": version.value.decode(),
                "device_name": device_name.value.decode(), "pci_bus": pci_bus.value.decode(),
                "initial_atomics_mode": initial_mode, "effective_atomics_mode": mode.value,
                "available_solution_indices": solutions,
                "requested_solution_index": args.solution_index,
                "gemm": {"api": "rocblas_gemm_ex" if gemm_ex is not None else "rocblas_sgemm", "transA": "T", "transB": "N",
                         "m": 24, "n": 51, "k": 16384, "lda": 16384, "ldb": 16384, "ldc": 24}}
        return invoke, fetch, synchronize, close, info
    except BaseException:
        for p in buffers:
            free(p)
        destroy(handle)
        raise


def torch_backend(args, x, weight):
    import torch
    torch.cuda.set_device(args.device)
    a, w = torch.from_numpy(x).cuda(), torch.from_numpy(weight).cuda()
    result = None

    def invoke():
        nonlocal result
        result = torch.matmul(a, w.t())

    def fetch():
        return result.cpu().numpy().copy()

    info = {"torch_version": torch.__version__, "torch_hip_version": torch.version.hip,
            "device": torch.cuda.get_device_properties(args.device).gcnArchName,
            "preferred_blas": str(torch.backends.cuda.preferred_blas_library()),
            "effective_atomics_mode": "unknown until queried/logged", "gemm": "torch.matmul(x, fn.t())"}
    return invoke, fetch, torch.cuda.synchronize, lambda: None, info


def torch_atomics_mode():
    import torch
    if not hasattr(torch.cuda, "current_blas_handle"):
        return "unavailable: no current_blas_handle API"
    hipblas_paths = [r["path"] for r in mappings() if "/libhipblas.so" in r["path"]]
    if len(hipblas_paths) != 1:
        return "unavailable: hipBLAS mapping ambiguous"
    lib = ct.CDLL(hipblas_paths[0])
    if not hasattr(lib, "hipblasGetAtomicsMode"):
        return "unavailable: hipblasGetAtomicsMode absent"
    mode = ct.c_int()
    checked(bind(lib, "hipblasGetAtomicsMode", [ct.c_void_p, ct.POINTER(ct.c_int)]),
            ct.c_void_p(torch.cuda.current_blas_handle()), ct.byref(mode))
    return mode.value


def rounding_check(args):
    import torch
    rng = np.random.default_rng(20261021)
    bits = rng.integers(0, 2**32, size=1000000, dtype=np.uint32)
    values = bits.view(np.float32)
    values = values[np.isfinite(values)].copy()
    edge_bits = np.array([0, 1, 0x7FFF, 0x8000, 0x8001, 0x7F8000,
                          0x7FFFFF, 0x800000, 0x3F808000, 0x3F818000,
                          0x7F7F7FFF, 0x7F7F8000, 0x80000001], dtype=np.uint32)
    values = np.concatenate((values, edge_bits.view(np.float32)))
    expected = torch.from_numpy(values.copy()).bfloat16().float().numpy().astype(np.float64)
    actual = bf16_rounded(values)
    report = {"sample_count": len(values), "finite_fp32_vs_torch_bf16_mismatches":
              int(np.count_nonzero(actual != expected)), "seed": 20261021,
              "includes": "random finite FP32 bits; signed zero, subnormal, ties-to-even and overflow edges"}
    with np.load(args.bundle, allow_pickle=False) as bundle:
        ref = bundle["reference"].copy()
    expected_ref = torch.from_numpy(ref.copy()).bfloat16().float().numpy().astype(np.float64)
    report["saved_fp64_oracle_vs_torch_bf16_mismatches"] = int(np.count_nonzero(
        bf16_rounded(ref) != expected_ref))
    report["scope"] = "Conversion validation only; not proof for every FP64 value or BF16 device rounding mode"
    with args.output.open("x") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report), flush=True)
    if report["finite_fp32_vs_torch_bf16_mismatches"] or report["saved_fp64_oracle_vs_torch_bf16_mismatches"]:
        raise AssertionError("BF16 conversion validation failed")


def asset_manifest(args):
    root = args.rocm_root.resolve()
    paths = set()
    for line in args.trace.read_text().splitlines():
        match = re.search(r'openat\([^,]+, "([^"]+)".*\)\s+=\s+\d+', line)
        if match and "/rocblas/library/" in match[1] and match[1].endswith((".dat", ".hsaco", ".co")):
            path = Path(match[1]).resolve()
            if not path.is_relative_to(root):
                raise ValueError(f"Foreign Tensile asset: {path}")
            paths.add(path)
    header = root / "include/rocblas/internal/rocblas-version.h"
    version = root / ".info/version"
    report = {"scope": "Successfully opened assets, not proof every opened kernel was executed",
              "trace": str(args.trace.resolve()), "trace_sha256": sha(args.trace),
              "rocm_root": str(root), "rocm_version": version.read_text().strip(),
              "version_header": str(header), "version_header_sha256": sha(header),
              "version_macros": [line for line in header.read_text().splitlines()
                                 if line.startswith("#define ROCBLAS_VERSION_") or "ROCBLAS_TENSILE_COMMIT_ID" in line],
              "opened_assets": [{"path": str(path), "sha256": sha(path), "bytes": path.stat().st_size}
                                for path in sorted(paths)]}
    with args.output.open("x") as f:
        json.dump(report, f, indent=2)
    print(json.dumps({"opened_assets": len(paths), "rocm_version": report["rocm_version"]}), flush=True)


def replay(args):
    if args.repeats < 32:
        raise ValueError("Requires >=32 executions")
    with np.load(args.bundle, allow_pickle=False) as bundle:
        x, weight, reference = (bundle[k].copy() for k in ("x", "weight", "reference"))
        metadata = json.loads(str(bundle["metadata"]))
    if x.shape != (51, 16384) or weight.shape != (24, 16384) or x.dtype != np.float32 or weight.dtype != np.float32:
        raise ValueError("Invalid input bundle layout")
    report = {"complete": False, "backend": args.backend, "device_index": args.device, "input": metadata,
              "reproducer_sha256": sha(__file__),
              "bundle_sha256": sha(args.bundle), "executions": args.repeats,
              "environment": {k: v for k, v in os.environ.items()
                              if k.startswith(("ROCBLAS", "TENSILE", "HIP_VISIBLE", "ROCR_VISIBLE", "LD_LIBRARY"))},
              "algorithm": "unknown; consult retained library diagnostics, not inferred from repeatability"}
    close = lambda: None
    try:
        invoke, fetch, synchronize, close, info = (
            torch_backend(args, x, weight) if args.backend == "torch" else direct_backend(args, x, weight))
        report.update(info)
        first, varying = None, None
        changed = 0
        max_delta = max_error = 0.0
        bf16_changed = bf16_reference_diff = 0
        ref_bf16 = bf16_rounded(reference)
        for _ in range(args.repeats):
            invoke()
            synchronize()
            actual = fetch()
            if not np.isfinite(actual).all():
                raise ValueError("Nonfinite GEMM output")
            max_error = max(max_error, float(np.max(np.abs(actual.astype(np.float64) - reference))))
            bf16_reference_diff = max(bf16_reference_diff, int(np.count_nonzero(bf16_rounded(actual) != ref_bf16)))
            if first is None:
                first = actual.copy()
            elif not np.array_equal(actual.view(np.uint32), first.view(np.uint32)):
                changed += 1
                varying = actual.copy() if varying is None else varying
                max_delta = max(max_delta, float(np.max(np.abs(actual - first))))
                bf16_changed = max(bf16_changed, int(np.count_nonzero(bf16_rounded(actual) != bf16_rounded(first))))
        for _ in range(10):
            invoke()
        synchronize()
        start = time.perf_counter()
        for _ in range(100):
            invoke()
        synchronize()
        report.update({"changed_comparisons": changed, "comparisons": args.repeats - 1,
                       "max_run_to_run_abs": max_delta, "max_error_vs_fp64": max_error,
                       "max_bf16_rounding_changes_vs_first": bf16_changed,
                       "max_bf16_rounding_differences_vs_fp64": bf16_reference_diff,
                       "mean_wall_ms": (time.perf_counter() - start) * 10,
                       "timing_method": "100 queued GEMMs, wall clock with device sync at boundaries, excludes D2H copies",
                       "loaded_libraries": mappings(), "complete": True})
        if args.backend == "torch":
            report["effective_atomics_mode"] = torch_atomics_mode()
        else:
            for record in report["loaded_libraries"]:
                if not Path(record["path"]).resolve().is_relative_to(args.rocm_root.resolve()):
                    raise RuntimeError(f"Late mixed ROCm dependency rejected: {record['path']}")
        with args.output.with_suffix(".npz").open("xb") as f:
            np.savez(f, first=first, varying=first if varying is None else varying)
    except BaseException as error:
        report["complete"] = False
        report["failure"] = repr(error)
        raise
    finally:
        try:
            close()
        except BaseException as error:
            report["complete"] = False
            report["cleanup_failure"] = repr(error)
        with args.output.open("x") as f:
            json.dump(report, f, indent=2)
        print(json.dumps({k: report[k] for k in (
            "complete", "backend", "device_index", "rocblas_version", "effective_atomics_mode",
            "changed_comparisons", "comparisons", "max_run_to_run_abs", "max_error_vs_fp64",
            "max_bf16_rounding_changes_vs_first", "max_bf16_rounding_differences_vs_fp64",
            "mean_wall_ms", "failure") if k in report}), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--diagnostic-log", type=Path,
                   help="Capture native stdout/stderr in an absent file; diagnostic timings are instrumented")
    sub = p.add_subparsers(dest="action", required=True)
    e = sub.add_parser("export")
    e.add_argument("--residual", required=True, type=Path)
    e.add_argument("--model", required=True, type=Path)
    e.add_argument("--layer", type=int, default=0)
    e.add_argument("--branch", choices=("attn", "ffn"), default="ffn")
    r = sub.add_parser("replay")
    r.add_argument("--bundle", required=True, type=Path)
    r.add_argument("--backend", choices=("torch", "rocblas"), required=True)
    r.add_argument("--rocm-root", type=Path)
    r.add_argument("--atomics", choices=("default", "allowed", "prohibited"), default="default")
    r.add_argument("--device", type=int, default=0)
    r.add_argument("--repeats", type=int, default=64)
    r.add_argument("--enumerate-solutions", action="store_true")
    r.add_argument("--solution-index", type=int)
    check = sub.add_parser("rounding-check")
    check.add_argument("--bundle", type=Path, required=True)
    assets = sub.add_parser("assets")
    assets.add_argument("--trace", type=Path, required=True)
    assets.add_argument("--rocm-root", type=Path, required=True)
    args = p.parse_args()
    if args.diagnostic_log:
        fd = os.open(args.diagnostic_log, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        os.dup2(fd, 1)
        os.dup2(fd, 2)
        os.close(fd)
    if args.output.exists() or args.output.with_suffix(".npz").exists():
        p.error("Output and snapshot paths must be absent")
    if args.action == "export":
        export(args)
    elif args.action == "rounding-check":
        rounding_check(args)
    elif args.action == "assets":
        asset_manifest(args)
    else:
        if args.backend == "rocblas" and args.rocm_root is None:
            p.error("Direct rocBLAS requires a complete --rocm-root")
        replay(args)
