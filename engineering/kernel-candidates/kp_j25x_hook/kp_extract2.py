"""Drafter training-data extraction v2. Default OFF: DSV4_KP_EXTRACT2_DIR=<dir>.

Fix vs kp_extract v1: v1 hooked GPUModelRunner.sample_tokens and read
execute_model_state.aux_hidden_states, which is None there (aux flows model.forward -> speculator,
not through execute_model_state). v2 hooks DeepseekV4Model.forward directly: when a draft is loaded
the forward returns (hidden_states, aux_hidden_states) where aux_hidden_states is the list of the
target's layer [40,41,42] reconstructed+averaged hidden states, each [T, 4096].

Teacher-forcing makes labels free: we drive a fixed corpus as prompts, so the target's greedy next
token for row t is just the next input token in the same sequence. We therefore store, per forward:
  aux_hidden  [T, 3*4096] fp16   (the exact draft input)
  input_ids   [T] int32
  positions   [T] int32          (so sequence boundaries = positions resetting; label[t]=input_ids of
                                   the row at position p_t+1 in the same contiguous run)
Offline we pair hidden[t] with the next-token label. Only rank 0 writes (aux is full-hidden,
replicated post-reduce across TP). Caps at DSV4_KP_EXTRACT2_MAX_TOKENS (default 2_000_000).
Measurement/offline ONLY; adds a D2H copy per forward. NOT in the prod chain."""
import functools, os, sys, importlib.abc

FLAG = 'DSV4_KP_EXTRACT2_DIR'
MODULE = 'vllm.models.deepseek_v4.amd.model'
_s = {'tokens': 0, 'shard': 0, 'buf_h': [], 'buf_i': [], 'buf_p': [],
      'cap': int(os.environ.get('DSV4_KP_EXTRACT2_MAX_TOKENS', '2000000')),
      'dir': os.environ.get(FLAG, ''),
      'flush_tokens': int(os.environ.get('DSV4_KP_EXTRACT2_FLUSH', '100000'))}


def _rank0():
    try:
        import torch.distributed as dist
        return (not dist.is_available()) or (not dist.is_initialized()) or dist.get_rank() == 0
    except Exception:
        return True


def _flush(force=False):
    import torch
    cur = sum(h.shape[0] for h in _s['buf_h'])
    if not (force or cur >= _s['flush_tokens']) or not _s['buf_h']:
        return
    path = os.path.join(_s['dir'], 'shard-%d-pid%d.pt' % (_s['shard'], os.getpid()))
    torch.save({'aux_hidden': torch.cat(_s['buf_h']),
                'input_ids': torch.cat(_s['buf_i']),
                'positions': torch.cat(_s['buf_p'])}, path)
    _s['shard'] += 1
    _s['buf_h'].clear(); _s['buf_i'].clear(); _s['buf_p'].clear()
    try:
        open(os.path.join(_s['dir'], 'progress.txt'), 'w').write(
            'tokens %d shards %d\n' % (_s['tokens'], _s['shard']))
    except Exception:
        pass


def patch(module):
    cls = module.DeepseekV4Model
    original = cls.forward
    if getattr(original, '_kp_extract2', False):
        return

    @functools.wraps(original)
    def forward(self, input_ids, positions, *a, **k):
        out = original(self, input_ids, positions, *a, **k)
        try:
            import torch
            if (_s['tokens'] < _s['cap'] and _rank0()
                    and isinstance(out, tuple) and len(out) == 2
                    and isinstance(out[1], (list, tuple)) and len(out[1]) > 0
                    and not torch.cuda.is_current_stream_capturing()):
                aux = out[1]
                h = torch.cat([x for x in aux], dim=-1).detach().to('cpu', torch.float16)
                ii = input_ids.detach().to('cpu').to(torch.int32).view(-1)
                pp = positions.detach().to('cpu').to(torch.int32).view(-1)
                n = min(h.shape[0], ii.shape[0], pp.shape[0])
                if n > 0:
                    _s['buf_h'].append(h[:n]); _s['buf_i'].append(ii[:n]); _s['buf_p'].append(pp[:n])
                    _s['tokens'] += n
                    _flush()
        except Exception as exc:
            try:
                open(os.path.join(_s['dir'], 'extract-error.txt'), 'a').write(repr(exc)[:300] + '\n')
            except Exception:
                pass
        return out

    forward._kp_extract2 = True
    cls.forward = forward
    import atexit
    atexit.register(lambda: _flush(force=True))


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
            if name != MODULE:
                return None
            for f in previous:
                meth = getattr(f, 'find_spec', None)
                spec = meth(name, path, target) if meth else None
                if spec is not None:
                    spec.loader = Loader(spec.loader)
                    return spec
            return None
    sys.meta_path.insert(0, Finder())
    if MODULE in sys.modules:
        patch(sys.modules[MODULE])
