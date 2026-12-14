"""Minimal language-only torchvision stub for vLLM Qwen3.5 imports.

The RDNA2 runtime intentionally does not ship a matching ROCm torchvision
extension. vLLM's Qwen3.5 text model imports Qwen-VL helpers at module import
time, so this package only satisfies those imports. Vision operations fail
explicitly if a multimodal path is accidentally used.
"""

from . import io, transforms

__version__ = "0.26.0"

__all__ = ["io", "transforms"]
