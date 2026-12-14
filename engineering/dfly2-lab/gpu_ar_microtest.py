"""Is stock RCCL all_reduce (P2P off, gfx1030) numerically sane? Compare dist.all_reduce(SUM) on bf16/fp32 decode- and
prefill-sized tensors against a CPU fp64 sum and the CPU ordered bf16 sum. Small tensors, few iterations."""
import os, json, torch, torch.distributed as dist
dist.init_process_group('nccl'); r = dist.get_rank(); W = dist.get_world_size(); torch.cuda.set_device(r)
cpu = dist.new_group(backend='gloo')
res = []
for shape in [(1, 5120), (4, 5120), (5, 5120), (64, 5120), (512, 5120)]:
    for dt in (torch.bfloat16, torch.float32):
        for it in range(5):
            g = torch.Generator(device='cuda').manual_seed(100 * r + it)
            x = (torch.randn(shape, generator=g, device='cuda') * (1 + r)).to(dt)
            y = x.clone(); dist.all_reduce(y)
            parts = [torch.empty_like(x.cpu()) for _ in range(W)]; dist.all_gather(parts, x.cpu(), group=cpu)
            ref64 = sum(p.double() for p in parts)
            o = parts[0].clone()
            for p in parts[1:]: o.add_(p)
            yc = y.cpu()
            err = (yc.double() - ref64).abs().max().item(); err_ord = (o.double() - ref64).abs().max().item()
            scale = ref64.abs().max().item()
            res.append(dict(shape=shape, dtype=str(dt), it=it, rccl_maxerr=err, ordered_maxerr=err_ord, scale=scale,
                            rccl_eq_ordered=bool(torch.equal(yc, o))))
torch.cuda.synchronize()
bad = [x for x in res if x['rccl_maxerr'] > 4 * max(x['ordered_maxerr'], 1e-6) + 1e-3 * x['scale']]
print(json.dumps(dict(rank=r, n=len(res), rccl_far_off=len(bad), eq_ordered=sum(x['rccl_eq_ordered'] for x in res),
                      worst=max(res, key=lambda x: x['rccl_maxerr'] / max(x['scale'], 1e-9)))), flush=True)
os.makedirs('/opt/deepseek-v41/kernels/kp_v41/ar-microtest-out', exist_ok=True)
json.dump(res, open('/opt/deepseek-v41/kernels/kp_v41/ar-microtest-out/rank%d.json' % r, 'w'))
dist.barrier(cpu); dist.destroy_process_group()
