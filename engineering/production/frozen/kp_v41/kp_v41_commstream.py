"""One CUDA stream per process for ALL host-flag collectives (kp_a2a gathers, kp_gred reduces).
Both protocols assume every rank issues its calls in the same order on a single in-order queue. Issuing them from
different streams (main vs Engram prefetch) lets their kernels interleave per rank and breaks that assumption.
run(fn): current stream -> comm stream (wait), fn() on comm stream, current stream waits on comm stream."""
import torch
_S = {}


def run(fn):
    if torch.cuda.is_current_stream_capturing():
        return fn()
    dev = torch.cuda.current_device()
    s = _S.get(dev)
    if s is None:
        s = _S[dev] = torch.cuda.Stream(device=dev)
    cur = torch.cuda.current_stream()
    s.wait_stream(cur)
    with torch.cuda.stream(s):
        out = fn()
    cur.wait_stream(s)
    if isinstance(out, torch.Tensor):
        out.record_stream(cur)
    return out
