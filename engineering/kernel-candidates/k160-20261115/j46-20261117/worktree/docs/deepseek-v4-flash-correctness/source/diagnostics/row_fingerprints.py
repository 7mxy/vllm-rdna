"""Bounded CPU SHA256s of real rows at existing Boundary43 capture points.

No computation is replaced. Invalid/out-of-causal score storage is never hashed.
Exact request/position mapping comes from the existing strict forward receipt.
"""
import fcntl
import hashlib
import json
from pathlib import Path
import struct

import boundary43 as b


def emit(stem, header, arrays):
    state = b.CURRENT.get()
    m = state['manifest']
    out = Path(m['output']) / 'row_fingerprints'
    out.mkdir(exist_ok=True)
    header['arrays'] = {}
    with (out / 'budget.lock').open('a+b') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        counter = out / 'bytes-used'
        used = int(counter.read_text()) if counter.exists() else 0
        size = sum(len(data) for data in arrays.values())
        if used + size > m['fingerprint_max_bytes']:
            raise RuntimeError('Row fingerprint byte budget exceeded')
        counter.write_text(str(used + size))
        for name, data in arrays.items():
            path = out / (stem + '-' + name + '.sha256')
            with path.open('xb') as stream:
                stream.write(data)
            header['arrays'][name] = dict(file=path.name, bytes=len(data), sha256=b.digest(data))
    b.exclusive_json(out / (stem + '.json'), header)


def hashes(data, n):
    if not n or len(data) % n:
        raise ValueError('Nonuniform real tensor rows')
    width = len(data) // n
    view = memoryview(data)
    return b''.join(hashlib.sha256(view[i * width:(i + 1) * width]).digest() for i in range(n))


def identity(layer, stage, start, end):
    state = b.CURRENT.get()
    receipt = state['full_receipt']
    return dict(rank=state['rank'], step=state['step'], layer=layer, stage=stage,
                execution=state['manifest']['execution'], token_start=start, token_end=end,
                positions=receipt['positions'][start:end], request_ids=receipt['request_ids'],
                receipt_sha256=b.digest(b.canonical(receipt)))


def attention(layer, stage, value):
    state = b.CURRENT.get()
    if state is None or stage not in ('q_ready', 'mqa_out'):
        return
    n = len(state['full_receipt']['positions'])
    if value.shape[0] < n:
        raise ValueError('Attention capture lacks real rows')
    tensor = value[:n]
    h = identity(layer, stage, 0, n)
    h.update(dtype=str(tensor.dtype), shape=list(tensor.shape), stride=list(tensor.stride()))
    stem = 'r%d-s%d-l%d-%s' % (state['rank'], state['step'], layer, stage)
    emit(stem, h, {stage: hashes(b.raw(tensor), n)})


def indexer(layer, token_start, token_end, q, q_scale, k, k_scale, weights,
            logits, selection, starts, ends):
    state = b.CURRENT.get()
    n = token_end - token_start
    if q.shape[0] != n or logits.shape[0] != n or selection.shape[0] != n:
        raise ValueError('Indexer chunk query alignment mismatch')
    lo, hi = starts.detach().cpu().tolist(), ends.detach().cpu().tolist()
    score_bytes = b.raw(logits)
    score_width = logits.shape[1] * logits.element_size()
    score_view = memoryview(score_bytes)
    score_hashes = []
    for row, (start, end) in enumerate(zip(lo, hi)):
        if not 0 <= start <= end <= logits.shape[1]:
            raise ValueError('Invalid real score range')
        first = row * score_width + start * logits.element_size()
        last = row * score_width + end * logits.element_size()
        score_hashes.append(hashlib.sha256(score_view[first:last]).digest())
    chosen = b.raw(selection)
    if selection.dtype.__str__() != 'torch.int32':
        raise ValueError('Unexpected selected-index dtype')
    width = selection.shape[1]
    membership = []
    for row in range(n):
        values = struct.unpack_from('<%di' % width, chosen, row * width * 4)
        membership.append(hashlib.sha256(struct.pack('<%di' % width, *sorted(values))).digest())
    h = identity(layer, 'indexer', token_start, token_end)
    h.update(score_starts=lo, score_ends=hi,
             q_dtype=str(q.dtype), q_shape=list(q.shape), weights_dtype=str(weights.dtype),
             score_dtype=str(logits.dtype), score_shape=list(logits.shape),
             selection_shape=list(selection.shape), selection_dtype=str(selection.dtype),
             k_shape=list(k.shape), k_dtype=str(k.dtype), k_sha256=b.digest(b.raw(k)),
             k_scale_shape=list(k_scale.shape), k_scale_dtype=str(k_scale.dtype),
             k_scale_sha256=b.digest(b.raw(k_scale)))
    arrays = dict(q=hashes(b.raw(q), n), weights=hashes(b.raw(weights), n),
                  scores=b''.join(score_hashes), selection=hashes(chosen, n),
                  membership=b''.join(membership))
    if q_scale is not None:
        arrays['q_scale'] = hashes(b.raw(q_scale), n)
    stem = 'r%d-s%d-l%d-indexer-t%d' % (state['rank'], state['step'], layer, token_start)
    emit(stem, h, arrays)
