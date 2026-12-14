"""CPU contract test: tiling the sorted route blocks reproduces the un-tiled call exactly."""
import sys, types
import torch
sys.path.insert(0, '/opt/deepseek-v41/kernels')
fake = types.ModuleType('dsv4_splitk_loader'); fake.load_library = lambda: None
sys.modules['dsv4_splitk_loader'] = fake
import kp_tiled_splitk as t

calls = []
def ordered(a, a_scales, out, w, scales, sorted_ids, expert_ids, padded, workspace, topk, block_m):
    """Semantic model of the kernel pair: per active slot, ascending-K FP32 partial sum into its route row."""
    assert padded.numel() == 1 and padded.dtype == torch.int32 and sorted_ids.is_contiguous()
    k, n = a.shape[1], out.shape[1]
    chunks = (k + 255) // 256
    blocks = sorted_ids.numel() // block_m
    assert workspace.shape == (chunks, blocks * block_m, n)
    calls.append(blocks)
    for b in range(blocks):
        if b * block_m >= int(padded[0]) or int(expert_ids[b]) == -1:
            continue
        e = int(expert_ids[b])
        for m in range(block_m):
            route = int(sorted_ids[b * block_m + m])
            if route // topk >= a.shape[0]:
                continue
            value = out[route].clone()
            for z in range(chunks):
                part = a[route // topk, z * 256:(z + 1) * 256].float() @ w[e, z * 256:(z + 1) * 256].float()
                value = value + (torch.zeros_like(part) + part)
            out[route] = value
            visited[route] += 1
t.torch = torch
torch.ops.dsv4_splitk_prototype.ordered = ordered

g = torch.Generator().manual_seed(7)
for (tokens, topk, block_m, k, n, experts, local) in [(40, 6, 8, 1024, 16, 16, 4), (70, 6, 8, 512, 8, 12, 3), (33, 1, 4, 768, 8, 8, 8), (9, 6, 2, 512, 8, 10, 5)]:
    rows = tokens * topk
    topk_ids = torch.stack([torch.randperm(experts, generator=g)[:topk] for _ in range(tokens)])
    # build moe_align_block_size-like metadata for local experts only (ignore_invalid_experts=True)
    sorted_list, expert_list = [], []
    for e in range(local):
        routes = (topk_ids.reshape(-1) == e).nonzero().flatten().tolist()
        while len(routes) % block_m:
            routes.append(rows)  # pad value
        for b in range(0, len(routes), block_m):
            expert_list.append(e)
        sorted_list += routes
    padded = torch.tensor([len(sorted_list)], dtype=torch.int32)
    capacity = rows + experts * (block_m - 1)
    capacity += (-capacity) % block_m
    sorted_ids = torch.full((capacity,), rows, dtype=torch.int32); sorted_ids[:len(sorted_list)] = torch.tensor(sorted_list, dtype=torch.int32)
    expert_ids = torch.full((capacity // block_m,), -1, dtype=torch.int32); expert_ids[:len(expert_list)] = torch.tensor(expert_list, dtype=torch.int32)
    a = torch.randn(rows if topk == 1 else tokens, k, generator=g)
    w = torch.randn(local, k, n, generator=g)
    outs = []
    for tile_bytes in (1 << 40, 1, 3 * (k // 256) * block_m * n * 4, 48 * 1024**2):
        visited = torch.zeros(rows + 1, dtype=torch.int32); calls.clear()
        out = torch.zeros(rows, n)
        t.tiled(a, None, out, w, None, sorted_ids, expert_ids, padded, topk, block_m, tile_bytes)
        active = sorted({r for r in sorted_list if r < rows})
        assert visited[:rows].sum() == len(active) and all(visited[r] == 1 for r in active), 'each active route exactly once'
        assert sum(calls) == capacity // block_m
        outs.append(out)
    assert len(calls) >= 1 and all(torch.equal(outs[0].view(torch.int32), o.view(torch.int32)) for o in outs[1:])
    per, tiles = t.plan(k, n, capacity, block_m, 1)
    assert per == 1 and len(tiles) == capacity // block_m
print('PASS tiled split-K CPU contract (4 shapes x 4 tile sizes, bitwise)')
