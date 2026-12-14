"""Offline check of captured V4.1 indexer prefill tensors (kp_v41_idxcap.py output). Usage: analyze_idxcap.py <dir>
For sampled rows i: ref_logits[i, j] = sum_h w[i,h] * relu(q[i,h,:] . k[j,:]) * k_scale[j]  over j in [cu_ks[i], cu_ke[i])
(DeepGEMM fp8_mqa_logits semantics). Reports (a) kernel logits vs ref, (b) kernel top-k vs torch.topk on the kernel's own
logits (top-k kernel check), (c) kernel top-k vs top-k of ref logits (end-to-end selection quality)."""
import glob, sys
import torch

for f in sorted(glob.glob(sys.argv[1] + '/*.pt')):
    c = torch.load(f, weights_only=False)
    q, k, ks, w = c['q'], c['k'], c['k_scale'], c['weights']
    cks, cke = c['cu_ks'].long(), c['cu_ke'].long()
    lr, lt, tk, T = c['logits_raw'].float(), c['logits_at_topk'].float(), c['topk'].long(), c['topk_tokens']
    print(f"== {f.split('/')[-1]} prefix={c.get('prefix')} rows={lr.shape[0]} q={tuple(q.shape)} {q.dtype} q_scale={None if c['q_scale'] is None else tuple(c['q_scale'].shape)} "
          f"k={tuple(k.shape)} {k.dtype} ks={tuple(ks.shape)} {ks.dtype} w={tuple(w.shape)} {w.dtype} logits={tuple(lr.shape)} topk={tuple(tk.shape)} T={T} kw={c['kw']}")
    qf, kf = q.float(), k.float()
    if qf.dim() == 2:
        qf = qf.view(qf.shape[0], w.shape[1], -1)
    if c['q_scale'] is not None:
        qf = qf * c['q_scale'].float().view(qf.shape[0], -1, 1)
    ksf = ks.float().view(-1)
    rows = sorted(set([0, lr.shape[0] // 3, lr.shape[0] // 2, lr.shape[0] - 1] + list(range(lr.shape[0] - 8, lr.shape[0]))))
    errs, tk_self, tk_ref = [], [], []
    for i in rows:
        a, b = int(cks[i]), int(cke[i])
        if b <= a:
            continue
        s = torch.relu(torch.einsum('hd,nd->hn', qf[i].double(), kf[a:b].double())) * ksf[a:b].double()
        ref = (w[i].double().view(-1, 1) * s).sum(0)
        got = lr[i, a:b].double() if lr.shape[1] >= b else lr[i, :b - a].double()
        err = float((got - ref).norm() / ref.norm().clamp_min(1e-30)); errs.append(err)
        n = b - a; kk = min(T, n)
        sel = set(int(x) for x in tk[i, :kk].tolist() if x >= 0)
        # kernel indices may be absolute (a..b) or relative (0..n); normalise to absolute
        if sel and max(sel) < n and a > 0:
            sel = {x + a for x in sel}
        own = lt[i, a:b] if lt.shape[1] >= b else lt[i, :n]
        own_sel = set((torch.topk(own, kk).indices + a).tolist())
        ref_sel = set((torch.topk(ref, kk).indices + a).tolist())
        tk_self.append(len(sel & own_sel) / kk); tk_ref.append(len(sel & ref_sel) / kk)
        if i in rows[:4] or i == rows[-1]:
            print(f"  row {i} span [{a},{b}) n={n} logits rel_err={err:.3e} topk_vs_own={len(sel & own_sel)/kk:.3f} topk_vs_ref={len(sel & ref_sel)/kk:.3f} "
                  f"sel_min={min(sel) if sel else None} sel_max={max(sel) if sel else None} nsel={len(sel)}")
    if errs:
        print(f"  SUMMARY logits rel_err median {sorted(errs)[len(errs)//2]:.3e} max {max(errs):.3e} | topk overlap vs own logits min {min(tk_self):.3f} | vs ref min {min(tk_ref):.3f}")
