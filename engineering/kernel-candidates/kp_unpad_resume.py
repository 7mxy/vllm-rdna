"""Test/fix: do NOT pad the first decode step of a resumed (prefix-cache / KV) request to 1+num_spec rows.
Default OFF: DSV4_KP_UNPAD_RESUME=1. Replicates rdna_extras e7df9c4a6's unpadded_resume_step but for every resume
(not only NIXL). Source-transforms Scheduler.schedule: the two lines that set num_new_tokens = 1+num_spec and
pad_spec_decode = True become a no-op, so the resume step runs its single real row. Everything else is unchanged.
Discriminates whether the cold-vs-prefix-cache logprob drift is the padding (then this makes cached==cold) or the
prefill-vs-decode boundary recompute (then it does not)."""
import inspect, os, sys, textwrap, types

FLAG = 'DSV4_KP_UNPAD_RESUME'
MODULE = 'vllm.v1.core.sched.scheduler'
_state = {'patched': False}


def patch(module):
    cls = module.Scheduler
    original = cls.schedule
    if getattr(original, '_kp_unpad', False):
        return
    import re
    src = textwrap.dedent(inspect.getsource(original))
    # Match the two lines that pad the resume step, regardless of indentation.
    pat = re.compile(r'(?P<i>[ \t]*)num_new_tokens = padded_num_tokens\n[ \t]*pad_spec_decode = True')
    m = list(pat.finditer(src))
    if len(m) != 1:
        raise RuntimeError('kp_unpad_resume: resume-pad lines not found (count=%d)' % len(m))
    src = pat.sub(lambda mm: mm.group('i') + 'pass  # kp_unpad_resume: keep the single real row', src)
    ns = dict(module.__dict__)
    exec(compile(src, module.__file__ + ':kp_unpad_resume', 'exec'), ns)
    fn = ns['schedule']
    fn._kp_unpad = True
    cls.schedule = fn
    _state['patched'] = True
    try:
        open(os.path.join(os.environ['ARM_OUT'], 'kp-unpad-marker-pid%d.json' % os.getpid()), 'w').write('{"patched": true}')
    except Exception:
        pass


def install_import_hook():
    if os.environ.get(FLAG) != '1':
        return
    import importlib.abc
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
