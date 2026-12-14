"""Reuse real executed ROCm indexer captures, all layers at declared positions."""
import os
from pathlib import Path
from types import SimpleNamespace

import boundary43 as b
from _b43_adapter import original

_impl = original('boundary43_indexer')


def capture_indexer(prefix, token_start, token_end, q, q_scale, k, k_scale,
                    weights, logits, selection, starts, ends):
    state = b.CURRENT.get()
    if state is None:
        return
    from vllm.model_executor.models.utils import extract_layer_index
    layer = extract_layer_index(prefix)
    m = state['manifest']
    if layer not in m['indexer_capture_layers']:
        return
    from row_fingerprints import indexer
    indexer(layer, token_start, token_end, q, q_scale, k, k_scale,
            weights, logits, selection, starts, ends)
    previous = m.get('indexer_capture_layer')
    try:
        m['indexer_capture_layer'] = layer
        _impl.capture_indexer(prefix, token_start, token_end, q, q_scale, k, k_scale,
                              weights, logits, selection, starts, ends)
    finally:
        m['indexer_capture_layer'] = previous
    # Activate the existing fingerprint function on the executed gfx1030 path,
    # only for the same real logical rows as the exact captures. No broad dumps.
    from vllm.model_executor.layers.sparse_attn_indexer import _indexer_fp_dump
    old_dump = os.environ.get('VLLM_DSV4_DUMP')
    try:
        os.environ['VLLM_DSV4_DUMP'] = str(Path(m['output']) / 'fingerprints')
        for req, position, row in state['rows']:
            if position not in m['indexer_capture_positions'] or not token_start <= row < token_end:
                continue
            local = row - token_start
            start, end = int(starts[local]), int(ends[local])
            _indexer_fp_dump(prefix, SimpleNamespace(token_start=position, token_end=position + 1),
                q[local:local + 1], None if q_scale is None else q_scale[local:local + 1],
                k[start:end], k_scale[start:end], logits[local:local + 1, start:end],
                selection[local:local + 1])
    finally:
        if old_dump is None:
            os.environ.pop('VLLM_DSV4_DUMP', None)
        else:
            os.environ['VLLM_DSV4_DUMP'] = old_dump
