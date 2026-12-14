"""Existing all-row SHA256 capture, limited to hidden/residual for bounded disk."""
from _b43_adapter import original

_impl = original('boundary43_full')
load = _impl.load
compare = _impl.compare


def capture_full_boundary(layer, hidden, residual, post_mix, res_mix):
    # Raw sampled boundaries still retain all four original components.
    # This all-position stream explicitly omits the two mix coefficient tensors.
    _impl.capture_full_boundary(layer, hidden, residual, None, None)
