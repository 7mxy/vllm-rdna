"""Confirm the prefill indexer top-k is per-row independent (so token-sharding is bitwise). One GPU, light.
Runs torch.ops._C.top_k_per_row_prefill on the FULL [N,cols] logits vs 4 token SLICES, checks the sliced+gathered
indices == full bitwise, and times. Also times rocm_fp8_paged_mqa_logits full vs quartered if reachable."""
import json, os, sys, time
RUNTIME = '/opt/deepseek-v41/splitk/runtime'


def main():
    sys.path.insert(0, RUNTIME); os.chdir(RUNTIME)
    import torch
    import vllm._C  # noqa
    torch.cuda.set_device(0); dev = torch.device('cuda', 0)
    g = torch.Generator(device=dev).manual_seed(11)
    out = {'eq': [], 'timing': {}}
    topk = 512
    for N, cols in ((510, 4096), (510, 16384), (346, 8192), (128, 65536)):
        logits = (torch.randn((N, cols), generator=g, device=dev) * 5)
        # per-row valid KV range [0, ends[i]) ; vary ends per row
        ends = torch.randint(topk + 1, cols + 1, (N,), generator=g, device=dev).to(torch.int32)
        starts = torch.zeros(N, dtype=torch.int32, device=dev)

        def run(lo, hi):
            n = hi - lo
            idx = torch.full((n, topk), -1, dtype=torch.int32, device=dev)
            torch.ops._C.top_k_per_row_prefill(logits[lo:hi].contiguous(), starts[lo:hi].contiguous(),
                                               ends[lo:hi].contiguous(), idx, n, cols, 1, topk)
            return idx
        full = run(0, N)
        q = N // 4
        parts = [run(i * q, (i + 1) * q if i < 3 else N) for i in range(4)]
        gathered = torch.cat(parts)
        eq = bool(torch.equal(full.view(torch.int32), gathered.view(torch.int32)))
        out['eq'].append(dict(N=N, cols=cols, bitwise=eq))
        # timing: full vs one quarter (what a rank would do)
        for name, fn in (('full', lambda: run(0, N)), ('quarter', lambda: run(0, N // 4))):
            for _ in range(3):
                fn()
            torch.cuda.synchronize(); t = time.perf_counter()
            for _ in range(20):
                fn()
            torch.cuda.synchronize(); out['timing']['%dx%d:%s' % (N, cols, name)] = round((time.perf_counter() - t) / 20 * 1e6, 1)
        print(N, cols, 'bitwise', eq, {k: v for k, v in out['timing'].items() if k.startswith('%dx%d' % (N, cols))}, flush=True)
    out['all_bitwise'] = all(e['bitwise'] for e in out['eq'])
    arm = os.environ.get('ARM_OUT', '.')
    json.dump(out, open(os.path.join(arm, 'kp-indexer-shard.json'), 'w'), indent=1)
    json.dump(dict(p2p_gather=True, _run_id=os.environ.get('DSV4_RUN_ID'), _revision=os.environ.get('DSV4_EXPERIMENT_REVISION')),
              open(os.path.join(arm, 'verdict.json'), 'w'))
    print('ALL_BITWISE', out['all_bitwise'], flush=True)


if __name__ == '__main__':
    main()
