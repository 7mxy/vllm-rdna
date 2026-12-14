"""DFly2 offline-probe dump (LAB only, opt-in): DFLY2_DUMP_DIR=<dir>.

Wraps amd.model.DeepseekV4Model.forward. On TP rank 0, outside graph capture, while <dir>/ARMED exists, saves per
forward step: positions, input_ids, the attention input (x that self.attn receives, i.e. attn_norm output after the
mHC pre-mix; amd/model.py:459) of layers 20/28/32/36, and the pre-norm final hidden (input of self.norm after
hc_collapse; amd/model.py:881-882), all bf16, to <dir>/st{n:05d}.safetensors. Read-only: no numerics change.
Needs eager steps that run every layer on every row (enforce-eager, --no-swa-bounded-replay)."""
import os, sys
import torch

D = os.environ.get('DFLY2_DUMP_DIR')
LAYERS = (20, 28, 32, 36)
_S = {'n': 0, 'cap': None, 'hooked': False}


def _log(m):
    sys.stderr.write('[dfly2-dump] %s\n' % m); sys.stderr.flush()


def _armed():
    return D and os.path.exists(os.path.join(D, 'ARMED'))


def install(mod):
    if not D:
        return
    os.makedirs(D, exist_ok=True)
    cls = mod.DeepseekV4Model
    if getattr(cls.forward, '_dfly2', False):
        return
    orig = cls.forward

    def _hook_layers(self):
        for L in LAYERS:
            attn = self.layers[L].attn

            def pre(module, args, _L=L):
                if _S['cap'] is not None:
                    _S['cap']['h%d' % _L] = args[1].detach().to(torch.bfloat16).cpu()
            attn.register_forward_pre_hook(pre)
        norm = self.norm
        nf = norm.forward

        def nforward(x, *a, **k):
            if _S['cap'] is not None:
                _S['cap']['final'] = x.detach().to(torch.bfloat16).cpu()
            return nf(x, *a, **k)
        norm.forward = nforward
        _S['hooked'] = True
        _log('hooks on layers %s + final norm input' % (LAYERS,))

    def forward(self, input_ids, positions, *a, **k):
        active = False
        try:
            if _armed() and input_ids is not None and not torch.cuda.is_current_stream_capturing():
                from vllm.distributed import get_tensor_model_parallel_rank
                active = get_tensor_model_parallel_rank() == 0
        except Exception as e:
            _log('check failed %r' % (e,))
        if active and not _S['hooked']:
            _hook_layers(self)
        _S['cap'] = {} if active else None
        out = orig(self, input_ids, positions, *a, **k)
        if active:
            try:
                cap = _S['cap']; _S['cap'] = None
                n = positions.shape[0]
                need = ['h%d' % L for L in LAYERS] + ['final']
                bad = [x for x in need if x not in cap or cap[x].shape[0] < n]
                if bad:
                    _log('step %d rows %d: missing/short %s (shapes %s) -> skipped' % (
                        _S['n'], n, bad, {k2: tuple(v.shape) for k2, v in cap.items()}))
                else:
                    from safetensors.torch import save_file
                    t = {x: cap[x][:n].contiguous() for x in need}
                    t['positions'] = positions.detach().long().cpu().contiguous()
                    t['input_ids'] = input_ids.detach().long().cpu().contiguous()
                    save_file(t, os.path.join(D, 'st%05d.safetensors' % _S['n']))
                    _S['n'] += 1
            except Exception as e:
                _log('save failed %r' % (e,))
        return out

    forward._dfly2 = True
    cls.forward = forward
    _log('installed (dir %s; dumps only while %s/ARMED exists)' % (D, D))
