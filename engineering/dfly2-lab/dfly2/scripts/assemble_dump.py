#!/usr/bin/env python3
"""Merge DFly2 dump step files into one sample file per request: python3 assemble_dump.py RESULTS_JSON DUMP_DIR OUT_DIR
Checks positions 0..T-1 contiguous and input_ids == prompt_ids + completion_ids; writes OUT_DIR/<name>.safetensors with
input_ids, h20/h28/h32/h36, final, prompt_len (the format score_dfly2.py reads)."""
import json, os, sys
import torch
from safetensors.torch import load_file, save_file
res = json.load(open(sys.argv[1])); D, O = sys.argv[2], sys.argv[3]
os.makedirs(O, exist_ok=True)
for s in res['samples']:
    ids = torch.tensor(s['prompt_ids'] + s['completion_ids'], dtype=torch.long); T = ids.numel()
    parts = [load_file(os.path.join(D, f)) for f in s.get('dump_files', [])]
    if not parts:
        print(s['name'], 'NO DUMP'); continue
    cat = {k: torch.cat([p[k] for p in parts]) for k in parts[0]}
    pos = cat['positions']
    # keep the rows of this request: positions 0..T-1 (drop any trailing decode row)
    keep = pos < T
    cat = {k: v[keep] for k, v in cat.items()}
    pos = cat['positions']
    ok = pos.numel() == T and torch.equal(pos, torch.arange(T)) and torch.equal(cat['input_ids'], ids)
    if not ok:
        print(s['name'], 'MISMATCH rows', pos.numel(), 'T', T, 'ids_eq', pos.numel() == T and torch.equal(cat['input_ids'], ids)); continue
    out = {k: cat[k].contiguous() for k in ('h20', 'h28', 'h32', 'h36', 'final')}
    out['input_ids'] = ids; out['prompt_len'] = torch.tensor([len(s['prompt_ids'])])
    save_file(out, os.path.join(O, s['name'] + '.safetensors'))
    print(s['name'], 'OK T', T, 'P', len(s['prompt_ids']))
