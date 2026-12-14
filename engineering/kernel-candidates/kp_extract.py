"""Drafter training-data extraction. Default OFF: DSV4_KP_EXTRACT_DIR=<dir>.
Wraps GPUModelRunner.sample_tokens (which holds BOTH aux_hidden_states = the target's layer-40/41/42 outputs that feed
the DSpark draft, and the sampled_token_ids). Per non-dummy step, appends to a shard: aux_hidden (fp16, [num_tokens, 3*4096])
and sampled_token_ids (int32), plus the per-request cu_num_logits so positions can be aligned offline. Caps at
DSV4_KP_EXTRACT_MAX_TOKENS (default 2_000_000). Measurement/offline only; adds a D2H copy per step."""
import functools, os, sys, importlib.abc

FLAG = 'DSV4_KP_EXTRACT_DIR'
MODULE = 'vllm.v1.worker.gpu.model_runner'
_s = {'tokens': 0, 'shard': 0, 'buf_h': [], 'buf_t': [], 'cap': int(os.environ.get('DSV4_KP_EXTRACT_MAX_TOKENS', '2000000')),
      'dir': os.environ.get(FLAG, ''), 'flush_tokens': int(os.environ.get('DSV4_KP_EXTRACT_FLUSH', '100000'))}


def _flush(force=False):
    import torch
    cur = sum(h.shape[0] for h in _s['buf_h'])
    if not (force or cur >= _s['flush_tokens']) or not _s['buf_h']:
        return
    path = os.path.join(_s['dir'], 'shard-%d-pid%d.pt' % (_s['shard'], os.getpid()))
    torch.save({'aux_hidden': torch.cat(_s['buf_h']), 'sampled': torch.cat(_s['buf_t'])}, path)
    _s['shard'] += 1; _s['buf_h'].clear(); _s['buf_t'].clear()


def patch(module):
    cls = module.GPUModelRunner
    original = cls.sample_tokens
    if getattr(original, '_kp_extract', False):
        return

    @functools.wraps(original)
    def sample_tokens(self, *a, **k):
        out = original(self, *a, **k)
        try:
            import torch
            if _s['tokens'] < _s['cap']:
                st = getattr(self, 'execute_model_state', None)
                aux = getattr(st, 'aux_hidden_states', None) if st is not None else None
                sampled = getattr(out, 'sampled_token_ids', None)
                if aux is not None and sampled is not None and not torch.cuda.is_current_stream_capturing():
                    h = (torch.cat(aux, dim=-1) if isinstance(aux, (list, tuple)) else aux).detach().to('cpu', torch.float16)
                    t = sampled.detach().to('cpu').to(torch.int32).view(-1)
                    _s['buf_h'].append(h); _s['buf_t'].append(t[:h.shape[0]] if t.shape[0] >= h.shape[0] else
                                                               torch.cat([t, t.new_full((h.shape[0]-t.shape[0],), -1)]))
                    _s['tokens'] += h.shape[0]; _flush()
                    if _s['tokens'] % 20000 < h.shape[0]:
                        try: open(os.path.join(_s['dir'], 'progress.txt'), 'w').write('tokens %d shards %d\n' % (_s['tokens'], _s['shard']))
                        except Exception: pass
        except Exception as exc:
            try: open(os.path.join(_s['dir'], 'extract-error.txt'), 'a').write(repr(exc)[:300] + '\n')
            except Exception: pass
        return out

    sample_tokens._kp_extract = True
    cls.sample_tokens = sample_tokens
    import atexit; atexit.register(lambda: _flush(force=True))


def install_import_hook():
    if not os.environ.get(FLAG):
        return
    os.makedirs(_s['dir'], exist_ok=True)
    previous = tuple(sys.meta_path)

    class Loader(importlib.abc.Loader):
        def __init__(self, o): self.o = o
        def create_module(self, spec): return self.o.create_module(spec)
        def exec_module(self, m): self.o.exec_module(m); patch(m)

    class Finder(importlib.abc.MetaPathFinder):
        def find_spec(self, name, path, target=None):
            if name != MODULE: return None
            for f in previous:
                meth = getattr(f, 'find_spec', None); spec = meth(name, path, target) if meth else None
                if spec is not None:
                    spec.loader = Loader(spec.loader); return spec
            return None
    sys.meta_path.insert(0, Finder())
    if MODULE in sys.modules:
        patch(sys.modules[MODULE])
