"""Fused checkpoint activation rounding on contiguous BF16 IQ expert inputs."""
import torch
import triton
import triton.language as tl


@triton.jit
def _round_blocks(inp, out, blocks, ROWS: tl.constexpr):
    row = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    col = tl.arange(0, 128)
    idx = row[:, None] * 128 + col[None, :]
    bits = tl.load(inp + idx, mask=row[:, None] < blocks, other=0).to(tl.uint16, bitcast=True).to(tl.int32)
    mag = bits & 0x7fff
    peak = tl.max(mag, 1)
    # 448 = 1.75 * 2**8. Mantissa 96 is exactly 1.75 in BF16.
    # ceil(log2(1e-4 / 448)) is -22 for the clamped zero/small blocks.
    scale_exp = tl.maximum((peak >> 7) - 127 - 8 + ((peak & 127) > 96).to(tl.int32), -22)
    # E4M3 normals have 3 fraction bits. Subnormal spacing is scale * 2**-9.
    step_exp = tl.maximum((mag >> 7) - 127 - 3, scale_exp[:, None] - 9)
    value = (mag << 16).to(tl.float32, bitcast=True)
    inv_step = ((127 - step_exp) << 23).to(tl.float32, bitcast=True)
    step = ((127 + step_exp) << 23).to(tl.float32, bitcast=True)
    units = value * inv_step
    lower = units.to(tl.int32)
    frac = units - lower.to(tl.float32)
    up = (frac > 0.5) | ((frac == 0.5) & ((lower & 1) != 0))
    rounded = (lower + up.to(tl.int32)).to(tl.float32) * step
    encoded = (rounded.to(tl.int32, bitcast=True) >> 16) | (bits & 0x8000)
    encoded = tl.where(peak[:, None] >= 0x7f80, 0x7fc0, encoded)
    tl.store(out + idx, encoded.to(tl.uint16).to(tl.bfloat16, bitcast=True), mask=row[:, None] < blocks)


def round_blocks(x):
    result = torch.empty_like(x)
    blocks = x.numel() // 128
    if blocks:
        _round_blocks[(triton.cdiv(blocks, 8),)](x, result, blocks, ROWS=8, num_warps=4)
    return result
