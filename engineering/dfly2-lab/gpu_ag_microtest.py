"""4-GPU micro test (first V4.1 window, needs the perf lock): kp_v41_gather vs gloo host gather vs stock RCCL,
on the real V4.1 Engram/SP shapes. Small tensors, a few hundred calls -> not a flat-out load.
Run: torchrun --nproc_per_node 4 gpu_ag_microtest.py   (KP_A2A_KEY set per run)"""
import os, sys, json
import torch, torch.distributed as dist
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kp_v41_gather as G

dist.init_process_group('nccl'); rank = dist.get_rank(); W = dist.get_world_size(); torch.cuda.set_device(rank)
cpu = dist.new_group(backend='gloo'); dev_group = dist.group.WORLD
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'kp_a2a'))
import kp_a2a_comm
comm = kp_a2a_comm.KpA2A.get(dev_group)
# V4.1: n_hash_cols = 3 ngram sizes x 8 heads = 24 -> 6 local; dim 256; SP hidden [T/4, 4, 5120]
shapes = [((1, 6, 256), 1), ((16, 6, 256), 1), ((8192, 6, 256), 1), ((2048, 6, 256), 0), ((512, 4, 5120), 0), ((1, 4, 5120), 0)]
res = []
for shape, dim in shapes:
    for it in range(20):
        g = torch.Generator(device='cuda').manual_seed(1000 * rank + it)
        x = torch.randn(shape, generator=g, device='cuda').to(torch.bfloat16)
        ours = G.exact_all_gather(x, dim, dev_group, W, rank, comm.slot, comm.all_to_all)
        parts = [torch.empty_like(x.cpu()) for _ in range(W)]; dist.all_gather(parts, x.cpu(), group=cpu)
        ref = torch.cat(parts, dim=dim)
        rccl = torch.empty((W * shape[0],) + shape[1:], dtype=x.dtype, device='cuda')
        dist.all_gather_into_tensor(rccl, x.movedim(dim, 0).contiguous() if dim else x.contiguous(), group=dev_group)
        ok = torch.equal(ours.cpu().view(-1).view(torch.uint8), ref.contiguous().view(-1).view(torch.uint8))
        rccl_ok = dim == 0 and torch.equal(rccl.cpu().view(-1).view(torch.uint8), ref.contiguous().view(-1).view(torch.uint8))
        res.append(dict(shape=shape, dim=dim, it=it, ours_exact=bool(ok), rccl_exact=bool(rccl_ok) if dim == 0 else None))
torch.cuda.synchronize()
# graph capture check: capture one gather, replay 10x with new data
x = torch.zeros((16, 6, 256), dtype=torch.bfloat16, device='cuda'); s = torch.cuda.Stream()
with torch.cuda.stream(s):
    gr = torch.cuda.CUDAGraph()
    with torch.cuda.graph(gr):
        y = G.exact_all_gather(x, 1, dev_group, W, rank, comm.slot, comm.all_to_all)
graph_ok = True
for it in range(10):
    x.copy_(torch.full_like(x, float(rank * 10 + it)))
    gr.replay(); torch.cuda.synchronize()
    exp = torch.cat([torch.full((16, 6, 256), float(r * 10 + it), dtype=torch.bfloat16) for r in range(W)], 1)
    graph_ok &= torch.equal(y.cpu(), exp)
summary = dict(rank=rank, ours_all_exact=all(r['ours_exact'] for r in res),
               rccl_exact_frac=sum(1 for r in res if r['rccl_exact']) / max(1, sum(1 for r in res if r['dim'] == 0)),
               graph_replay_exact=bool(graph_ok), err=int(comm.err.item()), n=len(res))
print(json.dumps(summary), flush=True)
out = os.environ.get('OUT', '/opt/deepseek-v41/kernels/kp_v41/microtest-out'); os.makedirs(out, exist_ok=True)
json.dump(dict(summary=summary, cases=res), open(os.path.join(out, 'rank%d.json' % rank), 'w'), default=str)
dist.barrier(cpu); dist.destroy_process_group()
