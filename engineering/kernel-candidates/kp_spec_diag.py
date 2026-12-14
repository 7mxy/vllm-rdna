"""Draft-miss diagnostic (measurement only). Default OFF: DSV4_KP_SPEC_DIAG=1. Sizes the drafter-retrain CEILING:
of the draft's rejected positions, how many were the target CONFIDENT about (retrainable: draft just wrong) vs
uncertain (not retrainable: nobody can predict them). Wraps RejectionSampler._verify; per draft row computes the
target softmax max-prob and whether the draft's token == target argmax, bucketed by draft position and accept/reject.
Writes $ARM_OUT/kp-spec-diag-pid<pid>.json: for each position k, counts + for MISSES the share with target_maxprob
in bands (>0.9 very confident, 0.5-0.9 confident, <0.5 uncertain). Heavy (softmax over vocab) -> measurement only."""
import functools, json, os, sys, importlib.abc

FLAG = 'DSV4_KP_SPEC_DIAG'
MODULE = 'vllm.v1.worker.gpu.spec_decode.rejection_sampler'
BANDS = (0.9, 0.5)
_s = {'pos': {}, 'steps': 0}


def _band(p):
    return '>0.9' if p >= BANDS[0] else ('0.5-0.9' if p >= BANDS[1] else '<0.5')


def _flush(force=False):
    if not (force or _s['steps'] % 50 == 0):
        return
    out = {'flag': FLAG, 'steps': _s['steps'], 'positions': {}}
    for k, d in sorted(_s['pos'].items()):
        tot = d['match'] + d['miss']
        miss_bands = d['miss_bands']
        mb = sum(miss_bands.values()) or 1
        out['positions'][str(k)] = dict(
            n=tot, accept_rate=round(d['match'] / tot, 4) if tot else None,
            miss=d['miss'],
            miss_confident_share=round((miss_bands.get('>0.9', 0) + miss_bands.get('0.5-0.9', 0)) / mb, 4),
            miss_bands={b: miss_bands.get(b, 0) for b in ('>0.9', '0.5-0.9', '<0.5')})
    try:
        json.dump(out, open(os.path.join(os.environ['ARM_OUT'], 'kp-spec-diag-pid%d.json' % os.getpid()), 'w'), indent=1)
    except Exception:
        pass


def patch(module):
    cls = module.RejectionSampler
    original = cls._verify
    if getattr(original, '_kp_spec_diag', False):
        return

    @functools.wraps(original)
    def _verify(self, logits, draft_logits, draft_sampled, pos, cu_num_logits,
                idx_mapping, idx_mapping_np, expanded_idx_mapping, expanded_local_pos, seq_lens_upper_bound_np):
        out = original(self, logits, draft_logits, draft_sampled, pos, cu_num_logits,
                       idx_mapping, idx_mapping_np, expanded_idx_mapping, expanded_local_pos, seq_lens_upper_bound_np)
        processed = out[0]
        try:
            import torch
            with torch.no_grad():
                tp = torch.softmax(processed.float(), dim=-1)
                tmax, targ = tp.max(dim=-1)
                match = (targ == draft_sampled)
                lp = expanded_local_pos.detach().to('cpu').tolist()
                mt = match.detach().to('cpu').tolist()
                mx = tmax.detach().to('cpu').tolist()
            for k, m, p in zip(lp, mt, mx):
                d = _s['pos'].setdefault(int(k), {'match': 0, 'miss': 0, 'miss_bands': {}})
                if m:
                    d['match'] += 1
                else:
                    d['miss'] += 1
                    b = _band(p); d['miss_bands'][b] = d['miss_bands'].get(b, 0) + 1
            _s['steps'] += 1
            _flush()
        except Exception:
            pass
        return out

    _verify._kp_spec_diag = True
    cls._verify = _verify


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
