"""Measurement only, default OFF (DSV4_KP_DRAFT_PROF=1): torch.profiler around DSparkSpeculator.propose for calls
[START, START+N) on every worker; writes $ARM_OUT/kp-draft-prof-pid<pid>.txt (key_averages by CUDA time) and .json."""
import functools
import importlib.abc
import os
import sys

FLAG = 'DSV4_KP_DRAFT_PROF'
MODULE = 'vllm.v1.worker.gpu.spec_decode.dspark.speculator'
START = int(os.environ.get('DSV4_KP_DRAFT_PROF_START', '400'))
COUNT = int(os.environ.get('DSV4_KP_DRAFT_PROF_N', '20'))
_s = dict(calls=0, prof=None, done=False)


def patch(module):
    cls = module.DSparkSpeculator
    original = cls.propose
    if getattr(original, '_kp_draft_prof', False):
        return

    @functools.wraps(original)
    def propose(self, *args, **kwargs):
        import torch
        _s['calls'] += 1
        n = _s['calls']
        if n in (1, 10, 100) or n % 200 == 0:
            try:
                with open(os.path.join(os.environ.get('ARM_OUT', '.'), 'kp-draft-prof-marker-pid%d.json' % os.getpid()), 'w') as st:
                    st.write('{"calls": %d, "done": %s}' % (n, 'true' if _s['done'] else 'false'))
            except Exception:
                pass
        if _s['done'] or torch.cuda.is_current_stream_capturing():
            return original(self, *args, **kwargs)
        if START <= n < START + COUNT and 'sync_patched' not in _s:
            import collections, traceback
            counter = _s.setdefault('sites', collections.Counter())
            originals = {}
            for name in ('item', 'tolist', '__bool__', '__int__', '__float__', '__index__'):
                fn = getattr(torch.Tensor, name)
                originals[name] = fn

                def make(fn, name):
                    def wrapped(t, *a, **k):
                        if t.is_cuda:
                            frames = traceback.extract_stack(limit=9)[:-1]
                            counter[name + ' | ' + ' <- '.join('%s:%d %s' % (f.filename.split('/vllm/')[-1], f.lineno, f.name)
                                                                for f in reversed(frames[-6:]))] += 1
                        return fn(t, *a, **k)
                    return wrapped
                setattr(torch.Tensor, name, make(fn, name))
            _s['sync_patched'] = originals
        if n == START:
            from torch.profiler import profile, ProfilerActivity
            _s['prof'] = profile(activities=[ProfilerActivity.CPU], record_shapes=True, with_stack=True)
            _s['prof'].__enter__()
        try:
            return original(self, *args, **kwargs)
        finally:
            if n == START + COUNT - 1 and _s['prof'] is not None:
                torch.cuda.synchronize()
                prof = _s['prof']
                prof.__exit__(None, None, None)
                _s['done'] = True
                for name, fn in _s.get('sync_patched', {}).items():
                    setattr(torch.Tensor, name, fn)
                try:
                    with open(os.path.join(os.environ.get('ARM_OUT', '.'), 'kp-draft-syncs-pid%d.txt' % os.getpid()), 'w') as st:
                        for site, c in _s.get('sites', {}).most_common(60):
                            st.write('%6d  %s\n' % (c, site))
                except Exception:
                    pass
                try:
                    out = os.environ.get('ARM_OUT', '.')
                    with open(os.path.join(out, 'kp-draft-prof-pid%d.txt' % os.getpid()), 'w') as stream:
                        stream.write('calls profiled: %d\n' % COUNT)
                        stream.write(prof.key_averages().table(sort_by='cuda_time_total', row_limit=60, max_name_column_width=90))
                        stream.write('\n\nitem/sync call stacks:\n')
                        for evt in prof.key_averages(group_by_stack_n=12):
                            if evt.key in ('aten::item', 'aten::_local_scalar_dense', 'aten::nonzero', 'cudaStreamSynchronize',
                                           'hipStreamSynchronize', 'aten::tolist', 'aten::is_nonzero'):
                                stream.write('%s count=%d cpu_total_us=%.0f\n  %s\n' % (evt.key, evt.count, evt.cpu_time_total,
                                                                                    '\n  '.join(evt.stack or [])))
                        stream.write('\n\nby input shape:\n')
                        stream.write(prof.key_averages(group_by_input_shape=True).table(sort_by='cuda_time_total', row_limit=40,
                                                                                        max_name_column_width=70))
                except Exception as exc:
                    with open(os.path.join(os.environ.get('ARM_OUT', '.'), 'kp-draft-prof-error-pid%d.txt' % os.getpid()), 'w') as s:
                        s.write(repr(exc))

    propose._kp_draft_prof = True
    cls.propose = propose
    try:
        with open(os.path.join(os.environ.get('ARM_OUT', '.'), 'kp-draft-prof-marker-pid%d.json' % os.getpid()), 'w') as st:
            st.write('{"patched": true}')
    except Exception:
        pass


def install_import_hook():
    if os.environ.get(FLAG) != '1':
        return
    previous = tuple(sys.meta_path)

    class Loader(importlib.abc.Loader):
        def __init__(self, original):
            self.original = original

        def create_module(self, spec):
            return self.original.create_module(spec)

        def exec_module(self, module):
            self.original.exec_module(module)
            patch(module)

    class Finder(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path, target=None):
            if fullname != MODULE:
                return None
            for finder in previous:
                method = getattr(finder, 'find_spec', None)
                spec = method(fullname, path, target) if method else None
                if spec is not None:
                    spec.loader = Loader(spec.loader)
                    return spec
            return None

    sys.meta_path.insert(0, Finder())
    if MODULE in sys.modules:
        patch(sys.modules[MODULE])
