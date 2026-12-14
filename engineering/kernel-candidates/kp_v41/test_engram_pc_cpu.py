"""CPU test of kp_v41_engram_pc.stage(): compact table + remapped ids reproduce what the original kernel would
read (row = global index), on the REAL Engram files (memmap, read-only)."""
import os, sys, types
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kp_v41_engram_pc as P
D = '/opt/deepseek-v41/model-storage/models/DeepSeek-V4.1-Flash-1017-REAP192-assembled'
tabs = P._index_tables(D)
print('tables', {k: (v['layer'], v['w'][2:], v['s'][2:]) for k, v in tabs.items()})
N = sorted(tabs)[0]; tab = P._Table(tabs[N])
TOTAL, LOCAL, W = 24, 6, 4
g = torch.Generator().manual_seed(0)
for rank in range(W):
    hs = rank * LOCAL
    # fake bucket layout: equal head sizes summing <= N
    hsz = N // TOTAL
    vs, ve = hs * hsz, (hs + LOCAL) * hsz
    emb = types.SimpleNamespace(_kp_pc=tab, head_start=hs, part_n_hash_cols=LOCAL, n_hash_cols=TOTAL,
                                vocab_start_idx=vs, vocab_end_idx=ve)
    ids = torch.randint(0, hsz * TOTAL, (37, TOTAL), generator=g)
    ids[3, hs] = -1
    comp, w, s = P.stage(emb, ids)
    # emulate the kernel: for owned (t,h) local = comp - vs -> must point at the file row ids[t,h]
    for t in range(ids.shape[0]):
        for h in range(hs, hs + LOCAL):
            i = int(ids[t, h])
            if vs <= i < ve:
                k = int(comp[t, h]) - vs
                assert bytes(w[k].view(torch.uint8).numpy()) == bytes(tab.w[i]), (rank, t, h)
                assert bytes(s[k].numpy()) == bytes(tab.s[i])
            else:
                assert int(comp[t, h]) == -1
        for h in list(range(0, hs)) + list(range(hs + LOCAL, TOTAL)):
            assert int(comp[t, h]) == -1
print('PASS stage() exact on real Engram rows for 4 ranks; lookups', P._ST['lookups'], 'rows', P._ST['rows'])
