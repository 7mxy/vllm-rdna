"""Load fine-tuned DSpark drafter tensors (arm-only, DSV4_KP_DSPARK_FT=<safetensors from dsv41-dspark-ft/export_ft.py>).
Wraps DSparkDeepseekV4ForCausalLM.load_weights: every checkpoint tensor whose name is in the file is replaced by the tuned one
(same names/dtypes/shapes as the checkpoint), so vLLM's normal loading/processing applies unchanged."""
import os, sys


def _log(m):
    sys.stderr.write('[kp-v41-dspark-ft] %s\n' % m); sys.stderr.flush()


def install(mod):
    path = os.environ.get('DSV4_KP_DSPARK_FT')
    if not path:
        return
    from safetensors import safe_open
    cls = mod.DSparkDeepseekV4ForCausalLM
    if getattr(cls.load_weights, '_kp_ft', False):
        return
    orig = cls.load_weights
    f = safe_open(path, 'pt', device='cpu')
    names = set(f.keys())

    def load_weights(self, weights):
        n = [0]

        def gen():
            for name, t in weights:
                if name in names:
                    n[0] += 1
                    yield name, f.get_tensor(name)
                else:
                    yield name, t
        out = orig(self, gen())
        _log('replaced %d / %d drafter tensors from %s' % (n[0], len(names), path))
        if n[0] != len(names):
            raise RuntimeError('dspark-ft: only %d of %d tuned tensors matched checkpoint names' % (n[0], len(names)))
        return out
    load_weights._kp_ft = True
    cls.load_weights = load_weights
    _log('installed (%d tensors in %s)' % (len(names), path))
