# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Diagnostic-only probe for the Ref50 worker-side runtime verification.

This module exists ONLY so an experimental run can log, once per worker
process, the effective flag values and identity the workers actually see. It
reads environment variables and logs; it does not change any numerical path,
kernel code, or launch configuration. Every helper is a no-op on failure, so
the probe can never break serving. Remove this file to revert.
"""

import hashlib
import os

_TAG = "REF50_WORKER_PROBE"


def _safe_ext_info():
    """(path, sha256) of the installed _rocm_C extension, or ('?','?')."""
    try:
        import vllm as _vllm_pkg

        cand = os.path.join(
            os.path.dirname(os.path.abspath(_vllm_pkg.__file__)),
            "_rocm_C.abi3.so",
        )
        if not os.path.isfile(cand):
            return "?", "?"
        h = hashlib.sha256()
        with open(cand, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        return cand, h.hexdigest()
    except Exception:
        return "?", "?"


def _safe_tp_rank():
    try:
        from vllm.distributed import get_tensor_model_parallel_rank

        return get_tensor_model_parallel_rank()
    except Exception:
        return "?"


def _emit(msg):
    try:
        # Lazy import so the probe never drags in logger deps at module load.
        from vllm.logger import init_logger

        init_logger(__name__).info(msg)
    except Exception:
        pass


def log_worker_probe(extra):
    """Log one line with PID, TP rank, extension identity and ``extra``."""
    path, sha = _safe_ext_info()
    msg = (
        f"{_TAG} pid={os.getpid()} tp_rank={_safe_tp_rank()} "
        f"ext_path={path} ext_sha256={sha} {extra}"
    )
    _emit(msg)
