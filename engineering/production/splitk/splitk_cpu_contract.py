"""CPU ordering/indexing oracle, not a simulation of gfx1030 DOT arithmetic.

Both functions model the qualified caller's fresh positive-zero FP32 output.
They are not claims about arbitrary pre-existing or aliased output contents.
Sorted buffer capacity can end in an incomplete unused block; valid padded_count
is bounded by the same complete-block floor used by the original native kernel.
"""
import numpy as np


def chunks(k):
    if k <= 0 or k % 128:
        raise ValueError('FP8 kernel ABI requires whole 128-element groups')
    return [(start, min(start + 256, k)) for start in range(0, k, 256)]


def address(z, slot, column, slots, columns):
    return (z * slots + slot) * columns + column


def routed_slots(sorted_ids, expert_ids, padded_count, block_m, rows):
    if block_m not in (1, 2, 4, 8) or padded_count < 0 or padded_count % block_m:
        raise ValueError('Invalid padded block metadata')
    if padded_count > (len(sorted_ids) // block_m) * block_m:
        raise ValueError('Padded count exceeds complete sorted blocks')
    result = []
    seen = set()
    for slot in range(padded_count):
        expert = expert_ids[slot // block_m]
        if expert == -1:
            continue
        route = sorted_ids[slot]
        if route < 0:
            raise ValueError('Negative routed token ID')
        if route >= rows:
            continue
        if route in seen:
            raise ValueError('Active output row would have overlapping writers')
        seen.add(route)
        result.append((slot, route))
    return result


def reference(partials, routes, rows):
    output = np.zeros((rows, partials.shape[2]), dtype=np.float32)
    for z in range(partials.shape[0]):
        part = np.zeros_like(output)
        for slot, route in routes:
            part[route] = np.add(np.float32(0), partials[z, slot], dtype=np.float32)
        output = np.add(output, part, dtype=np.float32)
    return output


def prototype(partials, routes, rows):
    workspace = np.full_like(partials, np.nan)
    for z in range(partials.shape[0]):
        for slot, route in routes:
            workspace[z, slot] = np.add(np.float32(0), partials[z, slot], dtype=np.float32)
    output = np.zeros((rows, partials.shape[2]), dtype=np.float32)
    for slot, route in routes:
        value = output[route]
        for z in range(partials.shape[0]):
            value = np.add(value, workspace[z, slot], dtype=np.float32)
        output[route] = value
    return output
