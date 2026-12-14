"""Prefix-cache hits aligned to the dense slice size (DSV4_KP_PREFIX_ALIGN=2048), so a cached request stays bit-identical to a cold one.

Exact prefill runs every M-dependent dense op on [0,S),[S,2S),... slices from the start of the prompt (prod steps and kp_v41_slice).
A prefix hit resumes at an arbitrary block boundary, shifting all later slices (FT29: every hit diverged). Here the hit length bound
is rounded down to a multiple of ALIGN before the lookup; if the groups' block sizes still return a non-multiple, the hit is
dropped (cold prefill). Cost: up to ALIGN-1 recomputed tokens per hit. Scheduler-side only; no effect unless the env var is set."""
import os, sys

A = int(os.environ.get('DSV4_KP_PREFIX_ALIGN', '0') or 0)
_S = {'hits': 0, 'aligned_tokens': 0, 'dropped': 0}


def _log(m):
    sys.stderr.write('[kp-v41-prefix-align] %s\n' % m); sys.stderr.flush()


def install(mod):
    if A <= 0:
        return
    M = mod.KVCacheManager
    if getattr(M.get_computed_blocks, '_kp_align', False):
        return
    orig = M.get_computed_blocks

    def get_computed_blocks(self, request, max_cache_hit_length=None):
        # With speculative decoding (eagle-style lookup margin + dropped tail block) and hybrid groups, vLLM does not return
        # exactly the bound, so search bounds k*A + d (largest k first) for a hit that is an exact multiple of A.
        top = request.get_max_cache_hit_length(max_cache_hit_length)
        tries = 0
        for k in range(top // A, 0, -1):
            for d in (0, 32, 64, 96, 128, 192, 256, -32, -64):
                bound = k * A + d
                if bound <= 0 or bound > top:
                    continue
                blocks, n, boundary = orig(self, request, bound)
                tries += 1
                if os.environ.get('DSV4_KP_PREFIX_ALIGN_DEBUG') == '1' and _S.get('dbg', 0) < 400:
                    _S['dbg'] = _S.get('dbg', 0) + 1
                    _log('DBG req %s top %d bound %d -> hit %d groups %s' % (getattr(request, 'request_id', '?')[-8:], top, bound, n, [len(b) for b in getattr(blocks, 'blocks', ())]))
                if n and n % A == 0:
                    _S['hits'] += 1; _S['aligned_tokens'] += n
                    if _S['hits'] in (1, 10, 100, 1000):
                        _log('aligned hit #%d: %d tokens (bound %d, top %d, %d lookups)' % (_S['hits'], n, bound, top, tries))
                    return blocks, n, boundary
                if n < (k - 1) * A or tries >= 24:          # the cached prefix is shorter than this k: try a smaller k
                    break
            if tries >= 24:
                break
        if top >= A:
            _S['dropped'] += 1
            if _S['dropped'] in (1, 10, 100):
                _log('no %d-aligned hit (top %d, %d lookups) -> cold prefill #%d' % (A, top, tries, _S['dropped']))
        return self.empty_kv_cache_blocks, 0, 0
    get_computed_blocks._kp_align = True
    M.get_computed_blocks = get_computed_blocks
    _log('installed: prefix-cache hits rounded down to multiples of %d tokens' % A)
