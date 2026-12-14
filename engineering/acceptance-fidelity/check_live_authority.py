"""Bounded input identity checks without loading the full drafter."""
import json
from pathlib import Path
import autoregressive_scorer as reference
import torch
from safetensors import safe_open
from controlled_replay import SAMPLES, load_capture, CAPTURES, difference


def main():
    reports = []
    targets = [torch.load(CAPTURES/f'target-{i}.pt',map_location='cpu',weights_only=True) for i in (1,2,3)]
    with safe_open(str(Path(reference.TARGET)/'kp-dense.safetensors'),'pt') as weights:
        embedding = weights.get_slice('embed.weight')
        for name in SAMPLES:
            sample,target,meta = load_capture(name)
            data = sample['inputs']
            mtp_input = sample['activations']['mtp_fusion'][0]['inputs']
            bonus = int(data['bonus'][0])
            exact_embedding = embedding[bonus:bonus+1].reshape(1,1,-1)
            checks = dict(shared_anchor_embedding=torch.equal(exact_embedding,mtp_input[0]),
                normalized_hidden_to_mtp=torch.equal(data['normalized_hidden'][:,None],mtp_input[1]))
            source = int(data['query_start'][1]-data['rejected'][0]-1)
            authority = 'unavailable: selected target row not independently recorded'
            for trace in targets:
                md = trace['metadata']
                if torch.equal(md['positions'],data['positions']):
                    recorded = trace['operations']['model.norm'][0]['output']
                    if source < recorded.shape[0]:
                        checks['independent_target_final_norm'] = torch.equal(recorded[source:source+1],data['normalized_hidden'])
                        authority = 'independent recorded target model.norm output'
            if not all(checks.values()):
                raise AssertionError((name,checks))
            reports.append(dict(sample=name,anchor=meta['anchor'],source_row=source,
                checks=checks,hidden_authority=authority,
                embedding_difference=difference(mtp_input[0],exact_embedding)))
    Path('live-authority.json').write_text(json.dumps(reports,indent=2))
    print(json.dumps(reports,indent=2))
    reference.assert_no_kfd()


if __name__ == '__main__':
    main()
