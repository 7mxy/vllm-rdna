"""Keep sliding-window cache blocks at prefix-cache checkpoints (DSV4_KP_SWA_CKPT=A, e.g. 2048; with DSV4_KP_PREFIX_ALIGN=A).

vLLM frees a request's sliding-window (SWA) blocks once they leave the window, so a later request can only get a prefix hit where
an earlier prompt ENDED (FT32). Exact prefill needs hits at multiples of A tokens (dense slices aligned from position 0). Here
remove_skipped_blocks keeps, for every checkpoint B = k*A, the blocks [B/bs - 2, B/bs] (the 128-token window before B plus the
one extra block speculative decoding drops from a hit), so after the request finishes those blocks stay in the prefix cache and a
hit can land exactly on B. Cost: 3 blocks (192 tokens) of SWA cache per A tokens per live request. Scheduler-side only."""
import os, sys

A = int(os.environ.get('DSV4_KP_SWA_CKPT', '0') or 0)
KEEP_AFTER = 1          # the block speculative decoding drops from a hit
_S = {'calls': 0}


def _log(m):
    sys.stderr.write('[kp-v41-swa-ckpt] %s\n' % m); sys.stderr.flush()


def keep_blocks(num_skipped_blocks, block_size, window=128):
    """Indices of blocks (< num_skipped_blocks) to keep: the cdiv(window-1, bs) blocks before each checkpoint B = k*A and the
    block starting at B (vLLM needs that many contiguous cached blocks for a SWA hit, plus one it drops for speculative decoding)."""
    step = A // block_size
    KEEP_BEFORE = -(-(window - 1) // block_size)
    keep = set()
    for kb in range(step, num_skipped_blocks + KEEP_AFTER + 1, step):
        for i in range(kb - KEEP_BEFORE, kb + KEEP_AFTER):
            if 0 <= i < num_skipped_blocks:
                keep.add(i)
    return keep


def segments(n, keep):
    """Maximal [s, e) runs of indices in [0, n) not in keep."""
    out, s = [], None
    for i in range(n):
        if i in keep:
            if s is not None:
                out.append((s, i)); s = None
        elif s is None:
            s = i
    if s is not None:
        out.append((s, n))
    return out


def install(mod):
    if A <= 0:
        return
    M = mod.SlidingWindowManager
    if getattr(M.remove_skipped_blocks, '_kp_ckpt', False):
        return

    def remove_skipped_blocks(self, request_id, processed_computed_tokens, num_prompt_tokens=None):
        n_tok = self.get_num_skipped_tokens(processed_computed_tokens)
        if n_tok <= 0 or request_id not in self.req_to_blocks:
            return
        bs = self.block_size
        if A % bs:
            raise RuntimeError('DSV4_KP_SWA_CKPT=%d is not a multiple of the SWA block size %d' % (A, bs))
        nsb = min(n_tok // bs, len(self.req_to_blocks[request_id]))
        keep = keep_blocks(nsb, bs, self.sliding_window)
        for s, e in segments(nsb, keep):
            self._remove_blocks_in_range(request_id, s, e)
        _S['calls'] += 1
        if _S['calls'] == 1:
            _log('first trim: request %s, block %d, window %d, %d skipped blocks, kept %d checkpoint blocks' % (request_id[-8:], bs, self.sliding_window, nsb, len(keep)))
    remove_skipped_blocks._kp_ckpt = True
    M.remove_skipped_blocks = remove_skipped_blocks
    _log('installed: SWA blocks kept at every %d-token checkpoint' % A)
