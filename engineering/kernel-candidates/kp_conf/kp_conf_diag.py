"""Confidence-head calibration (measurement only). Default OFF: DSV4_KP_CONF_DIAG=1.
Turns on the DSpark confidence head (checkpoint has mtp.2.confidence_head; prod leaves it off because
enable_adaptive_verification is false) WITHOUT changing scheduling, and logs per decode step, single-request
batches only: number of logits rows, accepted drafts, and the 3 per-position confidences of the drafts being
verified. Output $ARM_OUT/kp-conf-diag-pid<pid>.jsonl. Drafts/outputs are unchanged (confidence is an extra
read-only head on the draft hidden state). Adds a host sync per step -> never prod."""
import atexit, functools, json, os, sys, importlib.abc

FLAG = 'DSV4_KP_CONF_DIAG'
SPEC = 'vllm.v1.worker.gpu.spec_decode.dspark.speculator'
SAMP = 'vllm.v1.worker.gpu.spec_decode.rejection_sampler'
_s = {'spec': None, 'rows': [], 'steps': 0, 'enabled': None, 'err': None}


def _path():
    return os.path.join(os.environ.get('ARM_OUT', '.'), 'kp-conf-diag-pid%d.jsonl' % os.getpid())


def _flush(force=False):
    if not _s['rows'] or not (force or len(_s['rows']) >= 50):
        return
    try:
        with open(_path(), 'a') as f:
            for r in _s['rows']:
                f.write(json.dumps(r) + '\n')
        _s['rows'] = []
    except Exception:
        pass


def patch_spec(module):
    cls = module.DSparkSpeculator
    original = cls.load_draft_model
    if getattr(original, '_kp_conf', False):
        return

    @functools.wraps(original)
    def load_draft_model(self, *a, **k):
        model = original(self, *a, **k)
        try:
            has = model.model.confidence_head is not None
            if has:
                self.use_confidence_head = True
            _s['spec'] = self
            _s['enabled'] = bool(has)
        except Exception as e:  # measurement must not break the serve
            _s['err'] = repr(e)
        try:
            json.dump(dict(enabled=_s['enabled'], err=_s['err']),
                      open(os.path.join(os.environ.get('ARM_OUT', '.'), 'kp-conf-marker-pid%d.json' % os.getpid()), 'w'))
        except Exception:
            pass
        return model

    load_draft_model._kp_conf = True
    cls.load_draft_model = load_draft_model


def patch_samp(module):
    cls = module.RejectionSampler
    original = cls._verify
    if getattr(original, '_kp_conf', False):
        return

    @functools.wraps(original)
    def _verify(self, logits, draft_logits, draft_sampled, pos, cu_num_logits, *a, **k):
        out = original(self, logits, draft_logits, draft_sampled, pos, cu_num_logits, *a, **k)
        try:
            spec = _s['spec']
            ns = out[2].detach().to('cpu').tolist()
            if spec is not None and _s['enabled'] and len(ns) == 1:
                cu = cu_num_logits.detach().to('cpu').tolist()
                conf = spec.draft_token_confidence_probs[0].detach().float().to('cpu').tolist()
                _s['rows'].append(dict(n=int(cu[1] - cu[0]), acc=int(ns[0]) - 1, conf=[round(c, 5) for c in conf]))
            _s['steps'] += 1
            _flush()
        except Exception:
            pass
        return out

    _verify._kp_conf = True
    cls._verify = _verify


def install_import_hook():
    if os.environ.get(FLAG) != '1':
        return
    previous = tuple(sys.meta_path)
    targets = {SPEC: patch_spec, SAMP: patch_samp}

    class Loader(importlib.abc.Loader):
        def __init__(self, o, fn): self.o = o; self.fn = fn
        def create_module(self, spec): return self.o.create_module(spec)
        def exec_module(self, m): self.o.exec_module(m); self.fn(m)

    class Finder(importlib.abc.MetaPathFinder):
        def find_spec(self, name, path, target=None):
            if name not in targets: return None
            for f in previous:
                meth = getattr(f, 'find_spec', None); spec = meth(name, path, target) if meth else None
                if spec is not None:
                    spec.loader = Loader(spec.loader, targets[name]); return spec
            return None
    sys.meta_path.insert(0, Finder())
    for name, fn in targets.items():
        if name in sys.modules:
            fn(sys.modules[name])
    atexit.register(lambda: _flush(True))
