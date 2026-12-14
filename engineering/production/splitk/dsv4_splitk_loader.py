"""Explicit isolated-library selector; no fallback to an unverified extension.

Supported caller contract is the ref28 helper: positive-zero FP32 output,
separate routed rows, FP8 activations, contiguous packed weights/scales, and
moe_align_block_size metadata with unique active route IDs. Missing EP routes
remain zero; no routed-expert reduction is fused here.
"""
import hashlib
import os
from pathlib import Path

_loaded = None


def load_library():
    global _loaded
    import torch
    here = Path(__file__).resolve().parent
    path = Path(os.environ['DSV4_SPLITK_LIBRARY']).resolve(strict=True)
    digest = os.environ['DSV4_SPLITK_LIBRARY_SHA256']
    if not path.is_relative_to(here / 'build') or path.suffix != '.so':
        raise RuntimeError('Prototype library must be explicitly under this isolated build')
    identity = (str(path), digest)
    if _loaded is not None:
        if _loaded != identity:
            raise RuntimeError('Prototype identity changed in a live process')
        return
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise RuntimeError('Prototype library checksum mismatch')
    torch.ops.load_library(str(path))
    _loaded = identity


def ordered(a, a_scales, output, weights, scales, sorted_ids, expert_ids,
            padded_count, topk, block_m):
    import torch
    load_library()
    chunks = (a.shape[1] + 255) // 256
    slots = (sorted_ids.numel() // block_m) * block_m
    elements = chunks * slots * output.shape[1]
    cap = int(os.environ.get('DSV4_SPLITK_WORKSPACE_BYTE_CAP', 1536 * 1024**2))
    if elements * 4 > cap:
        raise RuntimeError('Prototype workspace cap exceeded; no silent reference fallback')
    workspace = torch.empty((chunks, slots, output.shape[1]),
                            dtype=torch.float32, device=output.device)
    torch.ops.dsv4_splitk_prototype.ordered(
        a, a_scales, output, weights, scales, sorted_ids, expert_ids,
        padded_count, workspace, topk, block_m)
    return workspace
