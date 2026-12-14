"""Sparse eager reads from the V4.1 paged FP8 cache, for DFly2 bring-up."""

import torch


def gather_fp8_latents(cache, slots, *, use_fnuz=False):
    """Return (bf16 latent rows, valid mask), preserving pick/window column order.

    `slots` is [requests, columns] in physical token units, with -1 for absent
    entries. `cache` is the engine's [blocks, block_size, record_bytes] view.
    Legacy 584-byte records store scales at the end of each *page*, not
    inline as with MXFP8; never flatten this cache into one-token pages.
    """
    if (cache.ndim != 3 or cache.dtype != torch.uint8 or slots.ndim != 2
            or slots.device != cache.device or slots.dtype not in (torch.int32, torch.int64)):
        raise ValueError("invalid packed KV inputs")
    blocks, block_size, width = cache.shape
    if (width not in (528, 584) or block_size <= 0 or blocks <= 0
            or cache.stride(0) < block_size * width or cache.stride(2) != 1):
        raise ValueError("unsupported packed FP8 KV layout")
    # Only the byte span of each page is re-viewed. Preserve padding between pages.
    pages = cache.as_strided((blocks, block_size * width), (cache.stride(0), 1))
    valid = (slots >= block_size) & (slots < blocks * block_size)  # page 0 is null
    safe = slots.long().masked_fill(~valid, 0)
    page = safe // block_size
    row = safe % block_size
    fp8_width, scale_width, group = (512, 16, 32) if width == 528 else (448, 7, 64)
    data = row * (528 if width == 528 else 576)
    scales = data + 512 if width == 528 else block_size * 576 + row * 8

    def read(start, count):
        columns = start[..., None] + torch.arange(count, device=cache.device)
        return pages[page[..., None], columns]

    dtype = torch.float8_e4m3fnuz if use_fnuz else torch.float8_e4m3fn
    values = read(data, fp8_width).view(dtype).float()
    exponent = read(scales, scale_width).float() - 127.0
    out = (values.unflatten(-1, (scale_width, group)) * exponent.exp2()[..., None])
    out = out.flatten(-2).to(torch.bfloat16)
    if width == 584:
        rope = read(data + 448, 128).contiguous().view(torch.bfloat16)
        out = torch.cat((out, rope), dim=-1)
    return out.masked_fill(~valid[..., None], 0), valid
