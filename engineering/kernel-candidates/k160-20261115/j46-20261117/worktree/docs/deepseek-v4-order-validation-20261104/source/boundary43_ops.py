"""Reuse existing per-position operation capture on all declared layers."""
import boundary43 as b
from _b43_adapter import original

_impl = original('boundary43_ops')


def capture_op(layer, stage, value):
    state = b.CURRENT.get()
    if state is None or layer not in state['manifest'].get('operation_layers', []):
        return
    from row_fingerprints import attention
    attention(layer, stage, value)
    spec = state['manifest']['operations']
    previous = spec.get('layer')
    try:
        spec['layer'] = layer
        _impl.capture_op(layer, stage, value)
    finally:
        spec['layer'] = previous
