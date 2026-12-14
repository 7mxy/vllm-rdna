"""Independent reads of actual fp8_ds_mla cache bytes and consumed CSR mapping.

No commit/rollback helper is imported. The packed page stores all 576-byte token
payloads before its 8-byte-per-token scale plane; reshape(-1,584) is NOT a row
reader. Native reference: sparse_mla_decode.cu:135-160.
"""
import hashlib

import torch


def consumed_csr(indices, indptr, num_rows, expected_queries=None):
    indices = indices.detach().cpu().to(torch.int64).flatten()
    indptr = indptr.detach().cpu().to(torch.int64).flatten()
    if indptr.numel() < 1 or indptr[0].item() != 0:
        raise ValueError('CSR must start at zero')
    if expected_queries is not None and indptr.numel() != expected_queries + 1:
        raise ValueError('CSR query count mismatch')
    if torch.any(indptr[1:] < indptr[:-1]):
        raise ValueError('Non-monotone CSR')
    consumed = int(indptr[-1])
    if not 0 <= consumed <= indices.numel():
        raise ValueError('CSR exceeds allocated capacity')
    selected = indices[:consumed].clone()
    if torch.any((selected < 0) | (selected >= num_rows)):
        raise ValueError('Consumed physical slot out of range')
    return selected, indptr.clone()


def read_packed_rows(cache, slots):
    if cache.dtype != torch.uint8 or cache.ndim != 3 or cache.shape[-1] != 584:
        raise ValueError('Expected actual [blocks,block_size,584] uint8 cache')
    blocks, block_size, _ = cache.shape
    if cache.stride(2) != 1 or cache.stride(1) != 584:
        raise ValueError('Unsupported inner page layout')
    slots = torch.as_tensor(slots, dtype=torch.int64, device=cache.device).flatten()
    if torch.any((slots < 0) | (slots >= blocks * block_size)):
        raise ValueError('Physical slot outside cache')
    pages = cache.view(blocks, block_size * 584)
    page_ids = slots // block_size
    offsets = slots % block_size
    data_columns = offsets[:, None] * 576 + torch.arange(576, device=cache.device)
    scale_columns = block_size * 576 + offsets[:, None] * 8 + torch.arange(8, device=cache.device)
    data = pages[page_ids[:, None], data_columns].detach().cpu()
    scales = pages[page_ids[:, None], scale_columns].detach().cpu()
    return dict(slots=slots.detach().cpu(), data=data, scales=scales,
                cache_shape=list(cache.shape), cache_stride=list(cache.stride()))


def read_consumed_cache(cache, indices, indptr, expected_queries):
    selected, pointers = consumed_csr(indices, indptr, cache.shape[0] * cache.shape[1], expected_queries)
    unique, inverse = selected.unique(sorted=True, return_inverse=True)
    packet = read_packed_rows(cache, unique)
    packet.update(csr_indices=selected, csr_indptr=pointers, csr_to_packet=inverse)
    return packet


def effective_bytes(packet):
    # Seven 64-element scales cover 448 FP8 dimensions. The eighth scale byte
    # is padding, loaded by uint2 but not used for any attention operand.
    return torch.cat((packet['data'], packet['scales'][:, :7]), dim=-1).contiguous()


def logical_rows_from_mapping(packet, block_table, token_to_request, positions, ratio=1):
    """Invert actual physical mappings independently; fail on ambiguous aliases."""
    block_size = packet['cache_shape'][1]
    result = []
    for query, position in enumerate(positions.tolist()):
        visible = (position + 1) // ratio
        blocks = (visible + block_size - 1) // block_size
        req = int(token_to_request[query])
        table = block_table[req, :blocks].tolist()
        start, end = packet['csr_indptr'][query:query + 2].tolist()
        row = []
        for physical in packet['csr_indices'][start:end].tolist():
            block, offset = divmod(physical, block_size)
            matches = [i for i, candidate in enumerate(table) if candidate == block]
            if len(matches) != 1:
                raise ValueError('Missing or ambiguous physical-to-logical cache mapping')
            logical = matches[0] * block_size + offset
            if logical >= visible:
                raise ValueError('Future KV row consumed by causal attention')
            row.append(logical)
        result.append(row)
    return result


def digest(packet):
    return hashlib.sha256(effective_bytes(packet).numpy().tobytes()).hexdigest()


def unpack(packet):
    data = packet['data'].contiguous()
    nope = data[:, :448].contiguous().view(torch.float8_e4m3fn).float()
    scales = torch.exp2(packet['scales'][:, :7].float() - 127).repeat_interleave(64, dim=1)
    rope = data[:, 448:576].contiguous().view(torch.bfloat16).float()
    return torch.cat((nope * scales, rope), dim=-1)


def compare_aligned_rows(left, right, atol=0., rtol=0.):
    """Caller must align logical keys; matching physical IDs is not sufficient."""
    a, b = unpack(left), unpack(right)
    if a.shape != b.shape:
        raise ValueError('Logical row alignment required before comparison')
    finite = bool(torch.isfinite(a).all() and torch.isfinite(b).all())
    return dict(effective_bytes_equal=torch.equal(effective_bytes(left), effective_bytes(right)),
                finite=finite, max_abs=float((a - b).abs().max()) if a.numel() else 0.,
                numerical_close=finite and torch.allclose(a, b, atol=atol, rtol=rtol),
                atol=atol, rtol=rtol)
