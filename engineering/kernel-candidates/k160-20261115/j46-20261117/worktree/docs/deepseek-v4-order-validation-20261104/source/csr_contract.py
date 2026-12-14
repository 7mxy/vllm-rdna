"""Validate the actual consumed CSR prefix, never undefined allocated tail."""
import struct


def consumed_extent(capacity, pointers, query_rows):
    if type(capacity) is not int or type(query_rows) is not int or capacity < 0 or query_rows < 0:
        raise ValueError('Invalid CSR capacity or query count')
    if len(pointers) != query_rows + 1 or not pointers or pointers[0] != 0:
        raise ValueError('Consumed CSR row-pointer shape/base mismatch')
    if any(type(value) is not int or value < 0 or value > capacity for value in pointers):
        raise ValueError('Consumed CSR pointer outside allocated capacity')
    if any(first > last for first, last in zip(pointers, pointers[1:])):
        raise ValueError('Consumed CSR pointers must be nondecreasing')
    return pointers[-1]


def validate_prefix(raw, pointers, query_rows, num_rows, require_sorted=False):
    if len(raw) % 4 or type(num_rows) is not int or num_rows < 0:
        raise ValueError('Invalid signed-int32 CSR bytes or referenced row bound')
    used = consumed_extent(len(raw) // 4, pointers, query_rows)
    prefix = raw[:used * 4]
    values = struct.unpack('<%di' % used, prefix)
    if any(value < 0 or value >= num_rows for value in values):
        raise ValueError('Invalid actual consumed selected index')
    if require_sorted:
        for first, last in zip(pointers, pointers[1:]):
            if any(a > z for a, z in zip(values[first:last], values[first + 1:last])):
                raise ValueError('Actual consumed CSR row is not canonical')
    return prefix
