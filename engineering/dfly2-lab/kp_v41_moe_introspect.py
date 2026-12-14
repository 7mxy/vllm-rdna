"""Log MoE runner reduction semantics per layer (arm-only, DSV4_KP_MOE_INTROSPECT=1): for target layer 3 and draft layers 40-42,
the first 3 eager calls per rank print moe_config tp/ep/sp flags, fused-output-reduced, kernel/prepare-finalize classes,
and the norms of shared_output, fused_output and the final result (so cross-rank sums can be checked from the logs)."""
import os, sys
import torch

_N = {}


def _log(m):
    sys.stderr.write('[kp-v41-moe-introspect] %s\n' % m); sys.stderr.flush()


def install(mod):
    R = mod.MoERunner
    if getattr(R.forward, '_kp_intro', False):
        return
    orig = R.forward
    unpack = mod._unpack

    def forward(self, hidden_states, router_logits, input_ids=None, shared_experts_input=None):
        try:
            li = self.layer_id if not callable(getattr(type(self), 'layer_id', None)) else self.layer_id()
        except Exception:
            li = -1
        want = li in (3, 40, 41, 42) and not torch.cuda.is_current_stream_capturing() and _N.get(li, 0) < 3
        if not want:
            return orig(self, hidden_states, router_logits, input_ids, shared_experts_input)
        _N[li] = _N.get(li, 0) + 1
        from vllm.distributed import get_tensor_model_parallel_rank
        rk = get_tensor_model_parallel_rank()
        ent = self._forward_entry
        cap = {}

        def wrapped(*a, **k):
            r = ent(*a, **k)
            sh, fu = unpack(r)
            cap['sh'] = None if sh is None else float(sh.float().norm())
            cap['fu'] = float(fu.float().norm())
            return r
        self._forward_entry = wrapped
        try:
            out = orig(self, hidden_states, router_logits, input_ids, shared_experts_input)
        finally:
            self._forward_entry = ent
        try:
            _report(self, rk, li, hidden_states, cap, out)
        except Exception as e:      # never break the forward
            _log('report failed: %r' % (e,))
        return out
    forward._kp_intro = True
    R.forward = forward
    _log('installed')


def _report(self, rk, li, hidden_states, cap, out):
        mc = self.moe_config
        qm = getattr(self, '_quant_method', None)
        mk = getattr(qm, 'moe_kernel', None)
        _log('rank%d layer %d call %d T=%d tp=%s ep=%s sp=%s skip_final=%s fused_reduced=%s quant=%s kernel=%s pf=%s | |shared| %s |fused| %.3f |out| %.3f' % (
            rk, li, _N[li], hidden_states.shape[0], mc.tp_size, mc.ep_size, mc.is_sequence_parallel, mc.skip_final_all_reduce,
            getattr(self, '_fused_output_is_reduced', '?'), type(qm).__name__, type(mk).__name__ if mk is not None else None,
            type(getattr(mk, 'prepare_finalize', None)).__name__ if mk is not None else None,
            cap.get('sh'), cap.get('fu', -1), float(out.float().norm())))
