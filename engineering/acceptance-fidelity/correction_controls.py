#!/usr/bin/env python3
"""Correction-only controlled CPU substitutions on recorded native backbone rows."""
import json
from pathlib import Path
import sys

import autoregressive_scorer as reference
import torch
import torch.nn.functional as F
from safetensors import safe_open
from controlled_replay import LAB, SAMPLES, load_capture, difference, prefix


@torch.inference_mode()
def main():
    from angelspec.models.draft.dflash import build_hidden_correction
    sys.path.insert(0,str(LAB))
    from slot_correction import GatedSlotCorrection
    torch.set_num_threads(8)
    correction = build_hidden_correction(reference.draft_config()).float().eval()
    state = {}
    index = json.loads((Path(reference.DRAFT)/'model.safetensors.index.json').read_text())['weight_map']
    prefix_name = 'model.hidden_correction.'
    for file in sorted(set(index.values())):
        with safe_open(str(Path(reference.DRAFT)/file),'pt') as weights:
            for name in weights.keys():
                if name.startswith(prefix_name):
                    state[name[len(prefix_name):]] = weights.get_tensor(name).float()
    correction.load_state_dict(state,strict=True)
    results = []
    with safe_open(str(Path(reference.TARGET)/'kp-dense.safetensors'),'pt') as weights:
        embed = weights.get_slice('embed.weight')
        head = weights.get_tensor('head.weight').float()
        for name in SAMPLES:
            sample,target,meta = load_capture(name)
            data = sample['inputs']
            hidden = sample['activations']['hidden_correction'][0]['inputs'][0].float()
            layers = data['layers']
            source = layers[data['correction_source']]
            positions = data['anchors'][:,None] + torch.arange(6)
            context = dict(latent=source[0].float(),indices=source[2],position_ids=positions,block_size=6)
            bonus = int(data['bonus'][0])
            anchor_embed = embed[bonus:bonus+1].float().reshape(1,1,-1)
            incremental = GatedSlotCorrection(correction,hidden,anchor_embed,context)
            prev = torch.full((1,6),data['mask_token_id'],dtype=torch.long)
            prev[:,:2] = bonus
            rows, full_ids, slot_ids, reverse_ids = [], [], [], []
            for slot in range(1,6):
                embedding = torch.stack([embed[int(i):int(i)+1][0] for i in prev[0]]).float()[None]
                full = correction(hidden,embedding,context=context)[:,slot]
                single = incremental.step(slot,embedding[:,slot:slot+1])
                reverse_context = dict(context, indices=context['indices'].flip(-1))
                reverse = correction(hidden,embedding,context=reverse_context)[:,slot]
                lf, ls, lr = [F.linear(x,head) for x in (full,single,reverse)]
                full_ids.append(int(lf.argmax(-1)[0]))
                slot_ids.append(int(ls.argmax(-1)[0]))
                reverse_ids.append(int(lr.argmax(-1)[0]))
                recorded = sample['activations']['hidden_correction'][slot-1]['output'][:,slot]
                rows.append(dict(slot=slot,
                    incremental_vs_full=difference(full,single),
                    reverse_sparse_vs_original=difference(full,reverse),
                    native_vs_cpu_full=difference(recorded,full),
                    projection_max_abs_incremental=float((lf-ls).abs().max()),
                    full_token=full_ids[-1],incremental_token=slot_ids[-1],reverse_token=reverse_ids[-1]))
                if slot < 5:
                    # FORCE identical feedback in every arm: captured native proposals.
                    prev[:,slot+1] = sample['proposals'][0,slot-1]
            results.append(dict(sample=name,anchor=meta['anchor'],target=target,rows=rows,
                full_ids=full_ids,incremental_ids=slot_ids,reverse_sparse_ids=reverse_ids,
                full_prefix=prefix(full_ids,target),incremental_prefix=prefix(slot_ids,target),
                reverse_prefix=prefix(reverse_ids,target),
                interpretation='Identical recorded native backbone and native feedback in all arms; later rows after a differing first proposal are not a self-fed rollout.'))
            Path('correction-controls.json').write_text(json.dumps(results,indent=2))
            print(name,full_ids,slot_ids,reverse_ids,flush=True)
    reference.assert_no_kfd()


if __name__ == '__main__':
    main()
