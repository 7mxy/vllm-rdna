"""Row slicing for superchunk prefill (DSV4_KP_SLICE_ROWS=S, e.g. 1024). Arm-only, default off.

Why: prod prefills in S-token steps, so every dense op sees M <= S rows. A superchunk step (MNBT = LPT = 8K/16K) lets the routed
experts stream their cold (host) weights once per superchunk instead of once per S tokens, but rocBLAS/torch pick kernels by M,
so a bigger M changes bits. Here every M-dependent op outside attention and the routed experts runs on row slices
[0,S),[S,2S),... of the step - the same shapes prod uses when steps start at multiples of S - so it keeps prod's bits and
bounds the temporaries. Wrapped: F.linear, einsum 'tgd,grd->tgr' (wo_a), the mHC pre projection (mhc_pre_delayed, row-wise),
GateLinear (router logits). Only for rows > S; smaller calls go straight through."""
import os, sys
import torch
import torch.nn.functional as F

S = int(os.environ.get('DSV4_KP_SLICE_ROWS', '0') or 0)
_S = {'linear': 0, 'einsum': 0, 'gate': 0, 'mhc': 0}


def _log(m):
    sys.stderr.write('[kp-v41-slice] %s\n' % m); sys.stderr.flush()


def _cap():
    try:
        return torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()
    except Exception:
        return False


def _rows(t):
    return t.numel() // t.shape[-1] if t.dim() >= 1 and t.shape[-1] else 0


def install_linear():
    if S <= 0 or getattr(F.linear, '_kp_slice', False):
        return
    inner = F.linear

    def linear(input, weight, bias=None):
        if isinstance(input, torch.Tensor) and input.dim() >= 2 and _rows(input) > S and not _cap():
            lead = input.shape[:-1]
            x2 = input.reshape(-1, input.shape[-1])
            n = x2.shape[0]
            parts = [inner(x2[i:i + S], weight, bias) for i in range(0, n, S)]
            _S['linear'] += 1
            return torch.cat(parts, 0).reshape(*lead, parts[0].shape[-1])
        return inner(input, weight, bias)
    linear._kp_slice = True
    F.linear = linear
    torch.nn.functional.linear = linear
    inner_e = torch.einsum

    def einsum(eq, *ops):
        if (eq == 'tgd,grd->tgr' and len(ops) == 2 and isinstance(ops[0], torch.Tensor) and ops[0].shape[0] > S
                and not _cap()):
            o, w = ops
            _S['einsum'] += 1
            return torch.cat([inner_e(eq, o[i:i + S], w) for i in range(0, o.shape[0], S)], 0)
        return inner_e(eq, *ops)
    einsum._kp_slice = True
    torch.einsum = einsum
    _log('installed linear+einsum slicing at %d rows' % S)


def install_gate(GLmod=None):
    if S <= 0:
        return
    import importlib
    GL = (GLmod or importlib.import_module('vllm.model_executor.layers.fused_moe.router.gate_linear')).GateLinear
    if getattr(GL.forward, '_kp_slice', False):
        return
    inner = GL.forward

    def forward(self, x):
        if x.dim() == 2 and x.shape[0] > S and not _cap():
            outs = [inner(self, x[i:i + S]) for i in range(0, x.shape[0], S)]
            _S['gate'] += 1
            if isinstance(outs[0], tuple):
                return (torch.cat([o[0] for o in outs], 0),) + tuple(outs[0][1:])
            return torch.cat(outs, 0)
        return inner(self, x)
    forward._kp_slice = True
    GL.forward = forward
    _log('installed GateLinear slicing at %d rows' % S)


def _wrap_rows(cls, tag):
    """Row-slice a per-token CustomOp: cut every arg of dim >= 2 whose dim 0 == n (weights here are 1-D or [24, 4H])."""
    if getattr(cls.forward, '_kp_slice', False):
        return
    inner = cls.forward

    def cut(a, i, n):
        return a[i:i + S] if isinstance(a, torch.Tensor) and a.dim() >= 2 and a.shape[0] == n else a

    def forward(self, first, *a, **k):
        n = first.shape[0] if isinstance(first, torch.Tensor) and first.dim() >= 2 else 0
        if n <= S or _cap():
            return inner(self, first, *a, **k)

        def run_slice(i):
            return inner(self, cut(first, i, n), *(cut(v, i, n) for v in a),
                         **{name: cut(value, i, n) for name, value in k.items()})

        def per_row(value):
            return isinstance(value, torch.Tensor) and value.dim() >= 1 and value.shape[0] == S

        first_result = run_slice(0)
        single_tensor = isinstance(first_result, torch.Tensor)
        first_parts = (first_result,) if single_tensor else first_result
        row_outputs = tuple(per_row(part) for part in first_parts)
        outputs = tuple(
            part.new_empty((n, *part.shape[1:])) if is_row else part
            for part, is_row in zip(first_parts, row_outputs)
        )

        def write_slice(i, parts):
            for dest, part, is_row in zip(outputs, parts, row_outputs):
                if is_row:
                    dest[i:i + S].copy_(part)

        write_slice(0, first_parts)
        del first_result, first_parts

        # Keep a single slice's temporaries live alongside the assembled
        # output. torch.cat held every slice while allocating a second copy.
        for i in range(S, n, S):
            result = run_slice(i)
            write_slice(i, (result,) if single_tensor else result)
            del result

        _S[tag] = _S.get(tag, 0) + 1
        return outputs[0] if single_tensor else outputs
    forward._kp_slice = True
    cls.forward = forward


def install_mhc(mod=None):
    """mHC pre (delayed) and post ops are per token: run them on S-row slices."""
    if S <= 0:
        return
    import vllm.model_executor.layers.mhc as M
    _wrap_rows(M.MHCPreDelayedOp, 'mhc_pre')
    _wrap_rows(M.MHCPostOp, 'mhc_post')
    _log('installed MHCPreDelayedOp + MHCPostOp slicing at %d rows' % S)


def stats():
    return dict(_S)
