"""Wrapper with the same API as kp_v41_dmaar_base.py; tries the pipelined RS exchange first
(DSV4_KP_DMA_AR_RS=1, sizes >= DSV4_KP_DMA_RS_MIN), else the original DMA path. The caller's first-4-calls bitwise
self-check vs kp_gred (kp_v41_reduce) still applies to whatever this returns."""
import importlib.util, os
_spec = importlib.util.spec_from_file_location('_kp_v41_dmaar_orig', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'kp_v41_dmaar_base.py'))
_orig = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(_orig)
_S = _orig._S
DmaExchange = _orig.DmaExchange


def maybe_reduce(group, value):
    import kp_v41_dmaar_rs as RS
    r = RS.maybe_reduce(group, value)
    if r is not None:
        return r
    return _orig.maybe_reduce(group, value)
