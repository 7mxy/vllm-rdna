"""CPU-only diagnostics. Sets here are analysis-only; never fed to attention."""
import hashlib
import math
import struct


def require(condition, message):
    if not condition:
        raise ValueError(message)


def union_ms(intervals):
    """Union, not sum, of possibly nested/overlapping event-clock intervals."""
    ordered = sorted(intervals)
    total = 0.0
    left = right = None
    for start, stop in ordered:
        require(math.isfinite(start) and math.isfinite(stop) and 0 <= start <= stop,
                "Invalid timing interval")
        if left is None:
            left, right = start, stop
        elif start <= right:
            right = max(right, stop)
        else:
            total += right - left
            left, right = start, stop
    return total + (right - left if left is not None else 0.0)


def coverage(indices, indptr, *, capacity_rows, segments, previous_physical=None,
             max_entries=1048576, max_materialized=1048576, cacheline_bytes=64):
    """Analyse the complete consumed prefix; ignore ONLY unused tensor capacity.

    A segment maps workspace rows to absolute sequence positions and then paged
    physical addresses. Gaps in a max-context workspace are NOT eligible rows.
    Masked -1 entries are distinguished from valid repeated references.
    """
    require(indptr and indptr[0] == 0, "Expected fresh builder CSR with zero offset")
    require(all(type(v) is int for v in indptr), "Noninteger row pointer")
    require(all(a <= b for a, b in zip(indptr, indptr[1:])), "Nonmonotonic row pointer")
    end = indptr[-1]
    require(0 <= end <= len(indices) and end <= max_entries, "Consumed prefix exceeds capacity/budget")
    require(capacity_rows >= 0 and cacheline_bytes > 0, "Invalid row/cacheline capacity")
    consumed = indices[:end]  # Preserve sequence exactly, including duplicates/sentinels.
    require(all(type(v) is int and -1 <= v < capacity_rows for v in consumed), "Out-of-range active index")
    valid = [v for v in consumed if v >= 0]
    unique = set(valid)
    eligible = {}
    row_output_bytes = {}
    physical_materialized = set()
    source_lines = set()
    output_bytes = 0
    for seg in segments:
        start, count = seg["row_start"], seg["count"]
        require(type(start) is int and type(count) is int and 0 <= start <= start + count <= capacity_rows,
                "Invalid materialized interval")
        require(len(eligible) + count <= max_materialized, "Materialized accounting budget exceeded")
        block_size = seg["block_size"]
        require(block_size > 0 and seg["sequence_start"] >= 0, "Invalid paged location")
        table = seg["block_table"]
        for i in range(count):
            row = start + i
            require(row not in eligible, "Overlapping materialized intervals")
            pos = seg["sequence_start"] + i
            block = pos // block_size
            require(block < len(table) and 0 <= table[block] < seg["physical_blocks"], "Physical block out of bounds")
            physical = table[block]
            data = seg["cache_base"] + physical * seg["block_stride"] + (pos % block_size) * 576
            scale = seg["cache_base"] + physical * seg["block_stride"] + block_size * 576 + (pos % block_size) * 8
            key = (data, scale)
            eligible[row] = key
            row_output_bytes[row] = seg["output_row_bytes"]
            physical_materialized.add(key)
            # Source-level requested spans, NOT measured DRAM transactions.
            table_addr = seg["table_base"] + seg["table_request_offset"] + block * 4
            for address, size in ((data, 576), (scale, 7), (table_addr, 4)):
                source_lines.update(range(address // cacheline_bytes, (address + size - 1) // cacheline_bytes + 1))
        output_bytes += count * seg["output_row_bytes"]
    require(unique <= eligible.keys(), "Referenced workspace row was not materialized")
    physical_refs = {eligible[v] for v in unique}
    had_previous = previous_physical is not None
    reusable = len(physical_refs & (previous_physical or set())) if had_previous else None
    payload = b"".join(struct.pack("<i", value) for value in consumed)
    materialized = len(eligible)
    result = dict(total_consumed_CSR_entries=end, valid_reference_entries=len(valid),
        masked_sentinel_entries=end - len(valid), unique_logical_KV_rows=len(unique),
        duplicate_valid_references=len(valid) - len(unique), eligible_KV_rows=materialized,
        workspace_capacity_rows=capacity_rows, materialized_KV_rows=materialized,
        coverage=(len(unique) / materialized if materialized else None),
        duplication=(end / len(unique) if unique else None),
        valid_duplication=(len(valid) / len(unique) if unique else None),
        unique_physical_referenced_rows=len(physical_refs),
        unique_physical_materialized_rows=len(physical_materialized),
        adjacent_physical_rows_reused=reusable,
        adjacent_reuse_fraction=(reusable / len(physical_refs) if physical_refs and had_previous else None),
        adjacent_predecessor_present=had_previous,
        ordered_consumed_prefix_sha256=hashlib.sha256(payload).hexdigest(),
        gather_source_requested_bytes=materialized * (576 + 7 + 4),
        gather_output_requested_bytes=output_bytes,
        potentially_avoidable_logical_rows=materialized - len(unique),
        hypothetical_avoidable_source_payload_bytes=(materialized - len(unique)) * 583,
        hypothetical_avoidable_output_bytes=sum(size for row, size in row_output_bytes.items() if row not in unique),
        estimated_distinct_source_cachelines=len(source_lines), cacheline_assumption_bytes=cacheline_bytes,
        measured_DRAM_bytes=None, sparse_kernel_requested_bytes=None,
        eligible_pool_definition="Actual materialized logical sequence/compressed/SWA intervals, excluding max-context workspace gaps; not all allocated cache slots",
        allocated_physical_slots_by_cache={str(s["cache_base"]): s["physical_blocks"]*s["block_size"] for s in segments},
        traffic_status="UNRESOLVED: requested bytes/line footprint are not DRAM traffic; aliases, cache reuse, coalescing, prefetch and repeated head passes matter",
        denominator_note="duplication uses all consumed slots as requested; valid_duplication excludes masked -1 slots; zero denominator -> null",
        complete_prefix=True, unused_capacity_entries=len(indices) - end)
    return result, physical_refs, payload
