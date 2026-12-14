"""Is partials.sum(dim=0) over [T, M, N] fp32 bit-identical when computed on row chunks of M? One GPU, light.
Writes $ARM_OUT/kp-sum-chunk.json + verdict.json."""
import json, os, sys
RUNTIME = '/opt/deepseek-v41/splitk/runtime'


def main():
    sys.path.insert(0, RUNTIME); os.chdir(RUNTIME)
    import torch
    torch.cuda.set_device(0); dev = torch.device('cuda', 0)
    g = torch.Generator(device=dev); g.manual_seed(7)
    out = []
    for t, n in ((16, 1024), (4, 8192), (16, 1536), (8, 4096), (2, 4096), (6, 32768), (16, 12288)):
        for m in (510, 346, 128, 64):
            p = torch.randn((t, m, n), generator=g, device=dev) * 3
            full = p.sum(dim=0)
            row = dict(t=t, n=n, m=m)
            for chunk in (256, 128, 64, 32):
                if chunk >= m:
                    continue
                parts = torch.cat([p[:, i:i + chunk].sum(dim=0) for i in range(0, m, chunk)])
                row['chunk%d' % chunk] = bool(torch.equal(full.view(torch.int32), parts.view(torch.int32)))
            # contiguous copy of a chunk (what a chunked GEMM would allocate)
            if m > 64:
                c = torch.cat([p[:, i:i + 64].contiguous().sum(dim=0) for i in range(0, m, 64)])
                row['contig64'] = bool(torch.equal(full.view(torch.int32), c.view(torch.int32)))
            out.append(row); print(json.dumps(row), flush=True)
    arm = os.environ.get('ARM_OUT', '.')
    json.dump(out, open(os.path.join(arm, 'kp-sum-chunk.json'), 'w'), indent=1)
    json.dump(dict(p2p_gather=True, _run_id=os.environ.get('DSV4_RUN_ID'), _revision=os.environ.get('DSV4_EXPERIMENT_REVISION')),
              open(os.path.join(arm, 'verdict.json'), 'w'))


if __name__ == '__main__':
    main()
