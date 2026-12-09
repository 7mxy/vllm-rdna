"""vllm 0.34 decoder SWA bounded replay: exact row window for V4.1 (DSV4_KP_REPLAY_WINDOW, e.g. 2668).

Upstream builds DecoderReplayLayers(config.sliding_window=128, ...): layers cut..39 run on each request's last 128 rows of a
prefill step. Each later layer has its own 128-token SWA, so a row's value at layer L depends on the previous 127 rows at
layer L-1; with only 128 rows kept, the early kept rows see truncated SWA context and the result is approximate. Keeping
W = 128 + 127 * (num_layers - cut) rows (20 layers -> 2668) makes the last 128 rows (their outputs and the SWA KV that decode
reads) exact. Only the replay ROW SELECTION changes; the attention window stays config.sliding_window.
Note: a prefill step trims only when its query length exceeds W, so MNBT must be well above W for a speedup."""
import os, sys


def _log(m):
    sys.stderr.write('[kp-v41-replay] %s\n' % m); sys.stderr.flush()


def install(mod):
    w = int(os.environ.get('DSV4_KP_REPLAY_WINDOW', '0') or 0)
    if w <= 0:
        return
    cls = mod.DecoderReplayLayers
    if getattr(cls.__init__, '_kp', False):
        return
    orig = cls.__init__

    def __init__(self, window, *a, **k):
        orig(self, max(int(window), w), *a, **k)
        _log('replay row window %d (attention window stays %d)' % (self.window, window))
    __init__._kp = True
    cls.__init__ = __init__
