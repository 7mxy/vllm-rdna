#!/usr/bin/env python3
"""Extend the 395-anchor receipt with scored tails and live greedy simulation."""
import argparse
import json
from pathlib import Path

import autoregressive_scorer as scorer
import torch
from anchor_selection import offline_policy, simulate_greedy
from controlled_replay import digest


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--base', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--threads', type=int, default=8)
    args = ap.parse_args()
    base = json.loads(args.base.read_text())
    path = Path(base['sample'])
    if path.name != 'p00.safetensors' or digest(path) != base['sample_sha256']:
        raise ValueError('simulation requires the exact captured p00 sample')
    ids, hidden, final, prompt = scorer.load_sample(path)
    if len(ids) != 414 or prompt != 14 or len(base['correctness']) != 395:
        raise ValueError('unexpected p00/anchor bounds')
    rows = {14+i: row for i,row in enumerate(base['correctness'])}
    torch.set_num_threads(args.threads)
    wrap, head, norm = scorer.build()
    tails = {}
    # Last four positions lack a full five-label window, but shall NOT be
    # guessed, skipped, or silently treated as target-only decoding.
    for anchor in range(409,413):
        depth = min(5,len(ids)-1-anchor)
        anchors = scorer.bounded_anchors(ids,hidden,final,prompt,anchor,anchor+1,
                                         depth_max=depth)
        tf, lt = scorer.score_teacher_forced(wrap,head,norm,ids,hidden,final,prompt,
                                           depth_max=depth,anchors=anchors)
        ar, la, preds = scorer.score_autoregressive(wrap,head,norm,ids,hidden,final,prompt,
                                                  depth_max=depth,anchors=anchors)
        analysis = scorer.analyze_sample(path.name,tf,lt,ar,la,preds)
        if analysis['prefix_match_rate'] != 1 or not analysis['causal_prefix_proposal_agreement']:
            raise AssertionError('tail causal prefix gate failed')
        rows[anchor] = tf[0].tolist()
        tails[str(anchor)] = dict(correctness=rows[anchor], equivalence=analysis)
        scorer.log(f'Tail anchor {anchor} complete depth {depth}')
    common = list(range(14,409))
    original = list(range(14,409,2))
    eos = json.loads((Path(scorer.TARGET)/'config.json').read_text())['eos_token_id']
    eos = eos if isinstance(eos,list) else [eos]
    result = dict(sample=str(path), sample_sha256=digest(path), base_receipt=str(args.base),
        base_sha256=digest(args.base), prompt_tokens=prompt, output_limit=400,
        tail_scores=tails, depths={},
        settings='Greedy fixed p00 continuation, trained six-slot backbone unchanged. Original sample used ignore_eos=true.',
        accounting='Prefill emits first target token. Decode emits contiguous accepted drafts plus one target token, clipped at EOS/output limit. No invented tail acceptance.')
    for depth in (1,3,5):
        result['depths'][str(depth)] = dict(
            original_offline_stride2=offline_policy(original,rows,depth),
            all_395_common_anchors=offline_policy(common,rows,depth),
            all_eligible_at_this_depth=offline_policy(list(range(14,len(ids)-depth)),rows,depth),
            simulated_live_ignore_eos=simulate_greedy(ids,prompt,rows,depth=depth,max_new_tokens=400,
                                                     eos_token_ids=eos,ignore_eos=True),
            simulated_live_honor_eos=simulate_greedy(ids,prompt,rows,depth=depth,max_new_tokens=400,
                                                    eos_token_ids=eos,ignore_eos=False))
    args.out.write_text(json.dumps(result,indent=2))
    for depth, modes in result['depths'].items():
        scorer.log(depth,{k:(v.get('mean_emitted_length') if 'mean_emitted_length' in v else
            {key:v[key] for key in ('iteration_count','accepted_draft_tokens','emitted_tokens','stop_reason')})
            for k,v in modes.items()})
    scorer.assert_no_kfd()


if __name__ == '__main__':
    main()
