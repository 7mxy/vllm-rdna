"""CPU test: the hook strips only the outer eager-break wrapper and keeps the scoped body."""
import functools, os, sys, types, tempfile
os.environ.update(DSV4_KP_WOB_INLINE='1', ARM_OUT=tempfile.mkdtemp(), DSV4_STAGEJ15_SCOPE_FIX='1')
import kp_wob_inline as w
calls = []
def raw(self, x):
    calls.append('raw'); return x + 1
def scoped(fn):
    @functools.wraps(fn)
    def run(self, *a, **k):
        calls.append('scope'); return fn(self, *a, **k)
    run._stagej15_scoped = True
    return run
def eager_break(fn):
    @functools.wraps(fn)
    def brk(self, *a, **k):
        calls.append('break'); return fn(self, *a, **k)
    return brk
m = types.ModuleType('fake'); C = type('DeepseekV4RDNAAttention', (), {'_wo_b_rankstack_reduce_eager': eager_break(scoped(raw))}); m.DeepseekV4RDNAAttention = C
w.install_module(m)
assert C()._wo_b_rankstack_reduce_eager(1) == 2 and calls == ['scope', 'raw'], calls
print('kp_wob_inline cpu ok', w._state)
