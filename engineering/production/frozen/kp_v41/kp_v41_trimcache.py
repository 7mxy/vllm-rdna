"""Return fragmented cached GPU memory after big prefill steps (DSV4_KP_TRIM_CACHE=<min scheduled tokens>, e.g. 2048).

FT33/FT37: with prefix caching, a 211K prompt left 0.85-2.4 GiB reserved-but-unallocated in the caching allocator and a later
512 MiB / 2 MiB request OOM'd. After any step that scheduled >= N tokens (prefill), if >= 256 MiB is cached but unused,
torch.cuda.empty_cache() hands it back so the next big allocation gets a fresh segment. Decode steps are untouched; numerics
unchanged (allocator only). Expandable segments were rejected (FT39: kp_iq.moe_act self-check differs). No effect unless set."""
import os, sys

N = int(os.environ.get('DSV4_KP_TRIM_CACHE', '0') or 0)
_S = {'trims': 0, 'freed': 0}


def _log(m):
    sys.stderr.write('[kp-v41-trimcache] %s\n' % m); sys.stderr.flush()


def install(mod):
    if N <= 0:
        return
    cls = mod.GPUModelRunner
    if getattr(cls.execute_model, '_kp_trim', False):
        return
    orig = cls.execute_model

    def execute_model(self, scheduler_output, *a, **k):
        out = orig(self, scheduler_output, *a, **k)
        if getattr(scheduler_output, 'total_num_scheduled_tokens', 0) >= N:
            import torch
            slack = torch.cuda.memory_reserved() - torch.cuda.memory_allocated()
            if slack >= 256 << 20:
                torch.cuda.empty_cache()
                _S['trims'] += 1; _S['freed'] += slack - (torch.cuda.memory_reserved() - torch.cuda.memory_allocated())
                if _S['trims'] in (1, 10, 100, 1000, 10000):
                    _log('trim #%d: slack %.0f MiB, total freed %.1f GiB' % (_S['trims'], slack / 2**20, _S['freed'] / 2**30))
        return out
    execute_model._kp_trim = True
    cls.execute_model = execute_model
    _log('installed: empty_cache after steps with >= %d tokens when >= 256 MiB is cached unused' % N)
