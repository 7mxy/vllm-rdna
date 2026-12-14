"""Stage production + the r20 indexer correction into a new isolated tree.

The r20 correction is pure Python and flag-guarded (both flags default OFF), so
with the flags unset the staged tree is behaviourally identical to production.
Adds exactly three things:
  1. vllm/models/deepseek_v4/amd/rdna/attention.py: _CANONICAL_PREFILL_INDICES
     flag + _canonicalize_sparse_indices() + the guarded call before
     build_ragged_indices_from_dense.
  2. vllm/v1/attention/ops/rocm_aiter_mla_sparse.py: guarded stable-top-k block
     after the native prefill top-k call.
  3. boundary43_stable_topk_local.py at the tree root (importable via PYTHONPATH).
No HIP extension rebuild is required. Idempotent: refuses if markers already differ.
"""
import hashlib
import os
from pathlib import Path
import py_compile
import shutil
import sys

PROD = Path('<PRODUCTION>')
DEST = Path(os.environ.get('R20_DEST', '<DATA>/dsv4-r20cand-20261103'))
HELPER = Path('<WORKSPACE>/dsv4-correctness-reference-r20-20261031/'
              'investigation/boundary43_stable_topk_local.py')
HELPER_SHA = 'c7a69157010f27c0e36b49d6099e4149cf00b2ed33565dfed09f3d9363103da7'

ATTN = 'vllm/models/deepseek_v4/amd/rdna/attention.py'
INDEXER = 'vllm/v1/attention/ops/rocm_aiter_mla_sparse.py'

FLAG_BLOCK = '''logger = init_logger(__name__)

_CANONICAL_PREFILL_INDICES = os.environ.get(
    "VLLM_DSV4_CANONICAL_PREFILL_INDICES", "0"
) == "1"


def _canonicalize_sparse_indices(indices, lengths, num_rows):
    """Keep the selected multiset, canonicalize valid traversal, ignore padding."""
    if indices.ndim != 2 or indices.dtype not in (torch.int32, torch.int64):
        raise ValueError("Expected 2D signed integer indices")
    if lengths.numel() != indices.shape[0] or not 0 < num_rows < torch.iinfo(indices.dtype).max:
        raise ValueError("Invalid row lengths or bounds")
    width = indices.shape[1]
    columns = torch.arange(width, device=indices.device).unsqueeze(0)
    active = columns < lengths.clamp(min=0, max=width).reshape(-1, 1)
    valid = active & (indices >= 0) & (indices < num_rows)
    sentinel = torch.iinfo(indices.dtype).max
    ordered = torch.sort(torch.where(valid, indices, sentinel), dim=-1).values
    return torch.where(ordered == sentinel, -1, ordered)

'''

CALL_BLOCK = '''            if _CANONICAL_PREFILL_INDICES and self.compress_ratio == 4:
                combined_indices = _canonicalize_sparse_indices(
                    combined_indices, combined_lens, kv_rows.shape[0]
                )
            ragged_indices, ragged_indptr = build_ragged_indices_from_dense(
'''

STABLE_BLOCK = '''            if (
                _ON_GFX10X
                and compress_ratio == 4
                and __import__("os").environ.get("VLLM_DSV4_INDEXER_PREFILL_STABLE_TOPK") == "1"
            ):
                if logits.stride(1) != 1:
                    raise RuntimeError("stable C4 top-k requires native stride-1 local-index contract")
                from boundary43_stable_topk_local import stabilize_indexer_topk_
                stabilize_indexer_topk_(
                    logits, chunk.cu_seqlen_ks, chunk.cu_seqlen_ke, topk_indices,
                    row_tile=int(__import__("os").environ.get("VLLM_DSV4_INDEXER_PREFILL_STABLE_TOPK_ROWS", "32")),
                    check_native=bool(__import__("os").environ.get("B43_MANIFEST")),
                )
'''

INDEXER_ANCHOR = ('                    topk_tokens,\n'
                  '                )\n'
                  '\n'
                  '    if has_decode:\n')
INDEXER_REPLACEMENT = ('                    topk_tokens,\n'
                       '                )\n'
                       '\n'
                       + STABLE_BLOCK +
                       '\n    if has_decode:\n')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    assert sha(HELPER) == HELPER_SHA, 'r20 helper changed'
    if not DEST.exists():
        print('copying production tree ->', DEST, flush=True)
        shutil.copytree(PROD, DEST, symlinks=True)
    else:
        print('destination exists; applying idempotent edits', flush=True)

    # Regenerate both edited files from the pristine production copies each run
    # so the transform is deterministic and idempotent.
    attn = DEST / ATTN
    text = (PROD / ATTN).read_text()
    anchor = 'logger = init_logger(__name__)\n'
    assert text.count(anchor) == 1, 'attention.py logger anchor changed'
    text = text.replace(anchor, FLAG_BLOCK, 1)
    assert text.count('def _canonicalize_sparse_indices(') == 1
    anchor = '            ragged_indices, ragged_indptr = build_ragged_indices_from_dense(\n'
    assert text.count(anchor) == 1, 'attention.py build_ragged anchor changed'
    text = text.replace(anchor, CALL_BLOCK, 1)
    assert text.count('_CANONICAL_PREFILL_INDICES and self.compress_ratio == 4') == 1
    attn.write_text(text)

    indexer = DEST / INDEXER
    text = (PROD / INDEXER).read_text()
    assert text.count(INDEXER_ANCHOR) == 1, 'indexer prefill anchor changed'
    text = text.replace(INDEXER_ANCHOR, INDEXER_REPLACEMENT, 1)
    # Two occurrences: the flag and the _ROWS variant (substring match).
    assert text.count('VLLM_DSV4_INDEXER_PREFILL_STABLE_TOPK') == 2
    indexer.write_text(text)

    helper = DEST / HELPER.name
    shutil.copy2(HELPER, helper)
    os.chmod(helper, 0o644)

    py_compile.compile(str(attn), doraise=True)
    py_compile.compile(str(indexer), doraise=True)
    py_compile.compile(str(helper), doraise=True)

    # Default-OFF invariance: the new code is entirely inside flag guards.
    attn_text = attn.read_text()
    # 3 = flag def + env-var literal substring + call guard
    assert attn_text.count('_CANONICAL_PREFILL_INDICES') == 3
    print('staged OK')
    print('dest', DEST)
    print('attention.py sha256', sha(attn))
    print('indexer sha256', sha(indexer))
    print('helper sha256', sha(helper))
    print('extension sha256 (unchanged)',
          sha(DEST / 'vllm/_C_stable_libtorch.abi3.so'))


if __name__ == '__main__':
    main()
