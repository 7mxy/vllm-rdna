"""Remove host syncs from V4.1 prefill combine_topk_swa_indices (vllm.models.deepseek_v41.amd.rocm): torch.repeat_interleave with a
tensor `repeats` must sync to learn the output size; here it is always num_tokens (query_lens sums to the prefill token count), so pass
output_size=num_tokens. Profile 2026-11-21: 160 calls / 2K prefill, 0.9 s of aten::item. Same values, no sync. Env: DSV4_KP_NOSYNC=1."""
import inspect, sys, textwrap


def _log(m):
    sys.stderr.write('[kp-v41-nosync] %s\n' % m); sys.stderr.flush()


def patch(mod):
    src = textwrap.dedent(inspect.getsource(mod.combine_topk_swa_indices))
    a = "torch.arange(seq_lens.shape[0], device=seq_lens.device), query_lens\n    )"
    b = "torch.repeat_interleave(query_starts, query_lens)"
    if a not in src or b not in src:
        _log('pattern not found; combine_topk_swa_indices left unchanged'); return
    src = src.replace(a, "torch.arange(seq_lens.shape[0], device=seq_lens.device), query_lens, output_size=num_tokens\n    )")
    src = src.replace(b, "torch.repeat_interleave(query_starts, query_lens, output_size=num_tokens)")
    c = ("    flat_dst = rows[swa_mask] * combined_topk + swa_columns[swa_mask]\n"
         "    combined_indices.view(-1).index_copy_(0, flat_dst, swa_values[swa_mask])\n")
    if c in src:
        # boolean-mask indexing -> nonzero -> host sync (profile 2026-11-21: 360 calls, ~8 s stalled per 2K prefill). Dense scatter of
        # the SWA block instead: masked-out slots get -1, which is what they already hold (topk part wrote -1 beyond topk_lens and the
        # buffer is -1-initialised), and SWA columns never overlap valid top-k columns -> identical result, no sync.
        src = src.replace(c, "    combined_indices.scatter_(1, swa_columns.long(), torch.where(swa_mask, swa_values, torch.full_like(swa_values, -1)))\n")
        _log('combine_topk_swa_indices: masked index_copy_ -> dense scatter (no nonzero sync)')
    else:
        _log('swa mask pattern not found; left unchanged')
    ns = {}
    exec(compile(src, mod.__file__ + ':kp_nosync', 'exec'), mod.__dict__, ns)
    mod.combine_topk_swa_indices = ns['combine_topk_swa_indices']
    _log('combine_topk_swa_indices: repeat_interleave(output_size=num_tokens)')
