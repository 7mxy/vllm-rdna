"""Bounded diagnostic-only tensors for identical-input native/CPU replay."""

from collections import defaultdict
from contextlib import contextmanager
import os
from pathlib import Path

import torch

_TARGET_COUNTS = defaultdict(int)


def clone_tensors(value, *, cpu=False):
    if isinstance(value, torch.Tensor):
        return value.detach().to('cpu', copy=True) if cpu else value.detach().clone()
    if isinstance(value, dict):
        return {str(k): clone_tensors(v, cpu=cpu) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [clone_tensors(v, cpu=cpu) for v in value]
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    raise TypeError(f'unsupported replay value: {type(value)}')


class LiveReplay:
    """At most two samples after each acceptance transition, rank zero only.

    The driver arms capture only after API startup and removes the marker
    before benchmarks. Snapshots clone tensors rather than retain mutable KV.
    Extra copies/timing disturbance are diagnostic, never performance evidence.
    """

    def __init__(self, root):
        self.root = Path(root)
        self.counts = defaultdict(int)

    def begin(self, core, payload, sampled, rejected):
        if not (self.root / 'armed').is_file():
            return None
        if torch.distributed.is_initialized() and torch.distributed.get_rank() != 0:
            return None
        if len(sampled) != 1 or len(rejected) != 1:
            return None
        n, r = int(sampled[0]), int(rejected[0])
        if n + r != 6:
            return None  # Not a five-slot speculative verification transition.
        kind = 'full' if r == 0 else 'zero' if n == 1 else 'partial'
        if self.counts[kind] >= 2:
            return None
        self.counts[kind] += 1
        trace = dict(inputs=clone_tensors(payload), transition=kind, activations={})
        handles = []
        selected = {'mtp_fusion', 'hidden_correction', 'norm'}
        for i in range(len(core.model.layers)):
            selected.update(f'layers.{i}{suffix}' for suffix in
                            ('', '.input_layernorm', '.self_attn', '.post_attention_layernorm', '.mlp'))
        for name, module in core.model.named_modules():
            if name in selected:
                def hook(_module, inputs, output, name=name):
                    trace['activations'].setdefault(name, []).append(
                        dict(inputs=clone_tensors(inputs), output=clone_tensors(output)))
                handles.append(module.register_forward_hook(hook))
        return trace, handles

    def finish(self, recording, proposals):
        if recording is None:
            return
        trace, handles = recording
        for handle in handles:
            handle.remove()
        if proposals is None:
            return
        trace['proposals'] = proposals.detach().clone()
        trace = clone_tensors(trace, cpu=True)
        generation = trace['inputs']['generation']
        path = self.root / f"draft-{generation}-{trace['transition']}.pt"
        # Atomic enough for readers: only open a new path after all CPU copies.
        with path.open('xb') as stream:
            torch.save(trace, stream)
        print(f'DFLY2_REPLAY generation={generation} path={path}', flush=True)


def replay_from_environment():
    root = os.environ.get('DFLY2_REPLAY_DIR')
    return LiveReplay(root) if root else None


@contextmanager
def trace_target(model, batch):
    """Bounded target operation boundaries, up to DFLY2_TRACE_ROWS rows.

    Row zero is comparable across differing speculative widths. With
    DFLY2_TRACE_ROWS=4 the leading overlapping causal rows are captured too,
    so a four-row and a six-row verification can be compared directly. Do not
    copy full prefills or KV caches. This is an armed, rank-zero diagnostic.
    """
    root = os.environ.get('DFLY2_REPLAY_DIR')
    n = int(batch.num_tokens)
    rows = max(1, min(int(os.environ.get('DFLY2_TRACE_ROWS', '1')), n))
    if (not root or not 0 < n <= 16 or not (Path(root) / 'armed').is_file()
            or _TARGET_COUNTS[id(model)] >= 3
            or (torch.distributed.is_initialized() and torch.distributed.get_rank() != 0)):
        yield
        return
    _TARGET_COUNTS[id(model)] += 1
    count = _TARGET_COUNTS[id(model)]
    target = model.get_language_model() if hasattr(model, 'get_language_model') else model
    traces, handles = {}, []

    def first_rows(value):
        if isinstance(value, torch.Tensor):
            return (value[:rows] if value.ndim and value.shape[0] == n else value).detach().clone()
        if isinstance(value, (tuple, list)):
            return [first_rows(x) for x in value]
        if isinstance(value, dict):
            return {str(k): first_rows(x) for k, x in value.items()}
        return clone_tensors(value)

    selected = {'model.norm', 'model.hc_head'}
    for i in range(40):
        selected.update(f'model.layers.{i}{suffix}' for suffix in
                        ('', '.attn_norm', '.attn', '.ffn_norm', '.ffn'))
    for name, module in target.named_modules():
        if name in selected:
            def hook(_module, inputs, output, name=name):
                traces.setdefault(name, []).append(dict(inputs=first_rows(inputs), output=first_rows(output)))
            handles.append(module.register_forward_hook(hook))
    metadata = dict(request_ids=list(batch.req_ids), num_tokens=n,
                    input_ids=clone_tensors(batch.input_ids[:n]),
                    positions=clone_tensors(batch.positions[:n]),
                    query_start=clone_tensors(batch.query_start_loc[:batch.num_reqs + 1]),
                    idx_mapping=clone_tensors(batch.idx_mapping[:batch.num_reqs]),
                    seq_lens=clone_tensors(batch.seq_lens[:batch.num_reqs]))
    completed = False
    try:
        yield
        completed = True
    finally:
        for handle in handles:
            handle.remove()
        if completed:
            payload = clone_tensors(dict(metadata=metadata, operations=traces), cpu=True)
            path = Path(root) / f'target-{count}.pt'
            with path.open('xb') as stream:
                torch.save(payload, stream)
            print(f'DFLY2_TARGET_TRACE path={path}', flush=True)
