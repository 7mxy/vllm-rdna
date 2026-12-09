"""Probe the live vLLM DSpark drafter (arm-only, DSV4_KP_DSPARK_PROBE=<dir>; run EAGER, c1).

Saves on TP rank 0, for the first DSV4_KP_DSPARK_PROBE_N drafter forwards:
  ctx_*.pt   every precompute_and_store_context_kv call: main_x rows [n, H] + their positions
  fwd_*.pt   every drafter forward: input_ids, positions, per-layer residual-stream outputs (layers 40-42), final collapsed hidden,
             and the drafter logits (top-8 ids/values) from compute_logits
so train_dspark.py can be compared stage by stage on identical inputs.
"""
import os, sys
import torch

_ST = {'ctx': 0, 'fwd': 0, 'pending': None}


def _log(m):
    sys.stderr.write('[kp-v41-dspark-probe] %s\n' % m); sys.stderr.flush()


def install(mod):
    d = os.environ.get('DSV4_KP_DSPARK_PROBE')
    if not d:
        return
    os.makedirs(d, exist_ok=True)
    N = int(os.environ.get('DSV4_KP_DSPARK_PROBE_N', '300'))
    M, C = mod.DSparkDeepseekV4Model, mod.DSparkDeepseekV4ForCausalLM

    def rank0():
        from vllm.distributed import get_tensor_model_parallel_rank
        return get_tensor_model_parallel_rank() == 0

    o_ctx = M.precompute_and_store_context_kv

    def ctx(self, main_x, context_positions, context_slot_mappings=None):
        if context_slot_mappings is not None and _ST['ctx'] < 50 * N and rank0() and not torch.cuda.is_current_stream_capturing():
            torch.save({'main_x': main_x.detach().float().cpu(), 'pos': context_positions.detach().cpu()}, '%s/ctx_%05d.pt' % (d, _ST['ctx']))
            _ST['ctx'] += 1
        return o_ctx(self, main_x, context_positions, context_slot_mappings)
    M.precompute_and_store_context_kv = ctx

    o_fwd = M.forward

    def fwd(self, input_ids, positions, inputs_embeds=None):
        cap = torch.cuda.is_current_stream_capturing()
        rec = (not cap) and _ST['fwd'] < N and rank0()
        outs = []
        if rec:
            hooks = [l.register_forward_hook(lambda m, i, o: outs.append([t.detach().float().cpu() if torch.is_tensor(t) else None for t in (o if isinstance(o, tuple) else (o,))])) for l in self.layers]
        sub = []
        if rec:
            def mk(tag):
                def f(m, i, o):
                    ins = [t.detach().float().cpu() for t in i if torch.is_tensor(t)]
                    oo = o[0] if isinstance(o, tuple) else o
                    sub.append((tag, ins, oo.detach().float().cpu() if torch.is_tensor(oo) else None))
                return f
            for li, l in enumerate(self.layers):
                hooks.append(l.attn.register_forward_hook(mk('attn%d' % li)))
                hooks.append(l.ffn.register_forward_hook(mk('ffn%d' % li)))
        h = o_fwd(self, input_ids, positions, inputs_embeds)
        if rec:
            for x in hooks:
                x.remove()
            _ST['pending'] = {'ids': input_ids.detach().cpu(), 'pos': positions.detach().cpu(), 'layers': outs, 'hidden': h.detach().float().cpu(), 'sub': sub,
                              'ctx_calls': _ST['ctx']}
        return h
    M.forward = fwd

    o_lg = C.compute_logits

    def lg(self, hidden_states, *a, **k):
        out = o_lg(self, hidden_states, *a, **k)
        p = _ST['pending']
        if p is not None and out is not None and rank0() and not torch.cuda.is_current_stream_capturing():
            v, i = out.float().topk(8, -1)
            p['logits_top_i'], p['logits_top_v'], p['lg_hidden'] = i.cpu(), v.cpu(), hidden_states.detach().float().cpu()
            torch.save(p, '%s/fwd_%05d.pt' % (d, _ST['fwd']))
            _ST['fwd'] += 1; _ST['pending'] = None
            if _ST['fwd'] in (1, N):
                _log('saved %d drafter forwards (%d ctx calls) -> %s' % (_ST['fwd'], _ST['ctx'], d))
        return out
    C.compute_logits = lg
    _log('installed -> %s (first %d drafter forwards)' % (d, N))
