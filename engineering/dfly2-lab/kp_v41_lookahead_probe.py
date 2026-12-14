"""Lab-only measurement (DSV4_KP_LOOKAHEAD_PROBE=1): how well does layer L's MoE input predict layer L+1's experts?

For decode-sized steps (<= 16 rows) on backbone layers, applies layer L+1's router (same gate weights, bias, scoring, top-k)
to layer L's MoE input and counts how many of layer L+1's actual routes it predicts (also L+2). Graph-safe: layer inputs are
copied into buffers allocated during the eager warmup, counters are GPU tensors, and the counts are read between steps from a
GPUModelRunner.execute_model wrapper. Outputs are untouched (extra router GEMVs, results discarded). Eager mode crashed (FT41)."""
import os, re, sys
import torch

ON = os.environ.get('DSV4_KP_LOOKAHEAD_PROBE') == '1'
NL = int(os.environ.get('DSV4_KP_LOOKAHEAD_LAYERS', '40'))
_S = {'buf': {}, 'acc': None, 'steps': 0}


def _log(m):
    sys.stderr.write('[kp-v41-lookahead] %s\n' % m); sys.stderr.flush()


def install(mod):
    if not ON:
        return
    cls = mod.DeepseekV4MoE
    orig = cls.forward
    ftb = mod.fused_topk_bias

    def route(self, x, input_ids):
        logits, _ = self.gate(x)
        _, ids = ftb(hidden_states=x, gating_output=logits.float(), scoring_func=self.scoring_func,
                     e_score_correction_bias=self.gate.e_score_correction_bias, topk=self.n_activated_experts,
                     renormalize=self.renormalize, input_tokens=input_ids, hash_indices_table=self.gate.tid2eid,
                     routed_scaling_factor=self.routed_scaling_factor, bias_vl=self.gate.bias_vl,
                     image_sentinel_lo=self.image_sentinel_lo)
        return ids

    def forward(self, hidden_states, input_ids=None):
        T = hidden_states.shape[0]
        L = getattr(self, '_kp_L', None)
        if L is None:
            m = re.search(r'layers\.(\d+)\.', getattr(self.experts, 'layer_name', '') or '')
            L = self._kp_L = int(m.group(1)) if m else -1
        if 0 <= L < NL and T <= 16:
            capturing = torch.cuda.is_current_stream_capturing()
            if L not in _S['buf'] and not capturing:
                _S['buf'][L] = torch.zeros(16, hidden_states.shape[1], dtype=hidden_states.dtype, device=hidden_states.device)
                if _S['acc'] is None:
                    _S['acc'] = torch.zeros(4, dtype=torch.float32, device=hidden_states.device)
            if L in _S['buf'] and self.gate.tid2eid is None and _S['acc'] is not None:
                actual = route(self, hidden_states, input_ids)
                E = self.gate.weight.shape[0]
                if not _S.get('shown') and not capturing:
                    _S['shown'] = 1
                    torch.cuda.synchronize()
                    _log('L %d T %d E %d actual %s %s min %d max %d' % (L, T, E, tuple(actual.shape), actual.dtype, int(actual.min()), int(actual.max())))
                valid = (actual >= 0).float()                     # padded rows route to -1 (get_moe_padding_mask)
                am = torch.zeros(T, E, device=actual.device, dtype=torch.float32).scatter_(1, actual.long().clamp(0, E - 1), valid)
                for d, k in ((1, 0), (2, 2)):
                    xp = _S['buf'].get(L - d)
                    if xp is not None:
                        pred = route(self, xp[:T], input_ids)
                        _S['acc'][k:k + 1].add_((am.gather(1, pred.long().clamp(0, E - 1)) * (pred >= 0).float()).sum().reshape(1))
                        _S['acc'][k + 1:k + 2].add_(valid.sum().reshape(1))
            if L in _S['buf']:
                _S['buf'][L][:T].copy_(hidden_states)
        return orig(self, hidden_states, input_ids)
    cls.forward = forward
    _log('installed: router lookahead recall probe (decode, graph-safe)')


def install_runner(mod):
    if not ON:
        return
    cls = mod.GPUModelRunner
    orig = cls.execute_model

    def execute_model(self, *a, **k):
        out = orig(self, *a, **k)
        _S['steps'] += 1
        if _S['steps'] % 100 == 0 and _S['acc'] is not None and (not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0):
            a_ = _S['acc'].tolist()
            _log('steps %d: lookahead-1 recall %.3f (%d routes), lookahead-2 recall %.3f (%d routes)' % (
                _S['steps'], a_[0] / max(a_[1], 1), a_[1], a_[2] / max(a_[3], 1), a_[3]))
        return out
    cls.execute_model = execute_model
