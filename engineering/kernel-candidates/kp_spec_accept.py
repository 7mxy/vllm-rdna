"""Per-draft-position acceptance histogram (measurement only). Default OFF: DSV4_KP_SPEC_ACCEPT=1.
Wraps RejectionSampler._verify and accumulates how many draft tokens were accepted per decode step
(num_sampled - 1 in {0..num_spec}). Writes $ARM_OUT/kp-spec-accept-pid<pid>.json periodically:
  hist[a] = number of decode rows that accepted exactly `a` drafts;
  per_position[k] = P(draft position k accepted | reached k) — tells whether the base head (k=0) or the
  Markov/sequential positions (k>=1) are the weak spot, i.e. where retraining the draft would pay.
Adds a host sync per step, so a MEASUREMENT window only, never prod."""
import functools, json, os, sys, importlib.abc

FLAG = 'DSV4_KP_SPEC_ACCEPT'
MODULE = 'vllm.v1.worker.gpu.spec_decode.rejection_sampler'
_state = {'hist': {}, 'steps': 0, 'rows': 0, 'patched': False}


def _flush(force=False):
    if not (force or _state['steps'] % 50 == 0):
        return
    hist = _state['hist']
    maxa = max(hist) if hist else 0
    rows = sum(hist.values()) or 1
    # reached[k] = rows whose accepted-run >= k ; accepted-at-k = rows with run >= k+1
    pp = []
    for k in range(maxa + 1):
        reached = sum(c for a, c in hist.items() if a >= k)
        acc = sum(c for a, c in hist.items() if a >= k + 1)
        pp.append(round(acc / reached, 4) if reached else None)
    out = dict(flag=FLAG, steps=_state['steps'], rows=sum(hist.values()),
               mean_accepted=round(sum(a * c for a, c in hist.items()) / rows, 4),
               hist={str(a): c for a, c in sorted(hist.items())}, per_position=pp)
    try:
        with open(os.path.join(os.environ['ARM_OUT'], 'kp-spec-accept-pid%d.json' % os.getpid()), 'w') as s:
            json.dump(out, s, indent=1)
    except Exception:
        pass


def patch(module):
    cls = module.RejectionSampler
    original = cls._verify
    if getattr(original, '_kp_spec_accept', False):
        return

    @functools.wraps(original)
    def _verify(self, *a, **k):
        processed, sampled, num_sampled = original(self, *a, **k)
        try:
            ns = num_sampled.detach().to('cpu').tolist()
            for n in ns:
                acc = int(n) - 1  # accepted drafts before the bonus token
                if acc >= 0:
                    _state['hist'][acc] = _state['hist'].get(acc, 0) + 1
            _state['steps'] += 1
            _flush()
        except Exception:
            pass
        return processed, sampled, num_sampled

    _verify._kp_spec_accept = True
    cls._verify = _verify
    _state['patched'] = True


def install_import_hook():
    if os.environ.get(FLAG) != '1':
        return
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
