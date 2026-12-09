"""Per-layer output dump for cross-version bisection (DSV4_KP_LAYERDUMP=<dir>). TP rank 0 only. Wraps
amd.model.DeepseekV4DecoderLayer.forward; on the first prefill chunk that starts at position 0 with >= 512 rows and
non-zero input ids (i.e. a real request, not the dummy profile run), saves rows [0, n//2, n-1] of every returned tensor
(float32) per layer, plus row stats, to <dir>/layer{idx:02d}.pt. Read-only, no numerics change."""
import os, sys
import torch

_S = {'armed': True, 'n': None, 'idx': {}, 'done': set()}


def _log(m):
    sys.stderr.write('[kp-v41-layerdump] %s\n' % m); sys.stderr.flush()


def install(mod):
    d = os.environ.get('DSV4_KP_LAYERDUMP')
    if not d:
        return
    os.makedirs(d, exist_ok=True)
    cls = mod.DeepseekV4DecoderLayer
    orig = cls.forward

    def forward(self, x, positions, input_ids, *a, **k):
        out = orig(self, x, positions, input_ids, *a, **k)
        try:
            if torch.cuda.is_current_stream_capturing():
                return out
            from vllm.distributed import get_tensor_model_parallel_rank
            if get_tensor_model_parallel_rank() != 0:
                return out
            n = positions.shape[0]
            key = id(self)
            if key not in _S['idx']:
                _S['idx'][key] = getattr(self, 'layer_idx', None)
                if _S['idx'][key] is None:
                    _S['idx'][key] = len(_S['idx']) - 1
            li = _S['idx'][key]
            if li in _S['done'] or n < 512 or input_ids is None:
                return out
            if int(positions[0].item()) != 0 or int((input_ids[:16] != 0).sum().item()) < 8:
                return out
            rows = torch.tensor([0, n // 2, n - 1], device=positions.device)
            rec = {'n': n, 'ids0': input_ids[:16].cpu()}
            for j, t in enumerate(out if isinstance(out, (tuple, list)) else (out,)):
                if isinstance(t, torch.Tensor) and t.dim() >= 2 and t.shape[0] == n:
                    tf = t.float()
                    rec['t%d' % j] = tf.index_select(0, rows).cpu()
                    rec['t%d_absmean' % j] = tf.abs().mean().item()
            torch.save(rec, os.path.join(d, 'layer%02d.pt' % li))
            _S['done'].add(li)
            if len(_S['done']) in (1, 43):
                _log('dumped layer %d (n=%d) -> %s' % (li, n, d))
        except Exception as e:
            _log('dump failed: %r' % (e,))
        return out
    cls.forward = forward
    ecls = getattr(mod, 'RocmEngram', None) or getattr(mod, 'Engram', None)
    if ecls is not None:
        eorig = ecls.forward
        edone = {}

        def eforward(self, hidden_states, hash_ids, token_mask=None):
            out = eorig(self, hidden_states, hash_ids, token_mask)
            try:
                from vllm.distributed import get_tensor_model_parallel_rank
                n = hash_ids.shape[0]
                if (get_tensor_model_parallel_rank() == 0 and not torch.cuda.is_current_stream_capturing() and n >= 512
                        and id(self) not in edone and int((hash_ids[:16] != 0).sum().item()) >= 8):
                    k = len(edone); edone[id(self)] = k
                    rows = torch.tensor([0, n // 2, n - 1], device=hash_ids.device)
                    rec = {'n': n, 'hash': hash_ids.index_select(0, rows).cpu(), 'hash_head': hash_ids[:64].cpu(),
                           'hid': hidden_states.float().index_select(0, rows).cpu(), 'out': out.float().index_select(0, rows).cpu(),
                           'mask': None if token_mask is None else token_mask[:64].cpu()}
                    torch.save(rec, os.path.join(d, 'engram%d.pt' % k)); _log('dumped engram %d (n=%d)' % (k, n))
            except Exception as e:
                _log('engram dump failed: %r' % (e,))
            return out
        ecls.forward = eforward
        _log('engram dump on %s' % ecls.__name__)
    _log('installed -> %s' % d)
