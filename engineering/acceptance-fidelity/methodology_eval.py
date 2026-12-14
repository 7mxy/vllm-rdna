#!/usr/bin/env python3
"""Bounded all-anchor evaluation of ONE explicitly captured continuation.

Policy comparison changes only anchor selection, not target continuation,
temperature, context or drafter predictions. Does not compare old/live workloads.
"""
import argparse
import json
from pathlib import Path

import autoregressive_scorer as scorer
import torch
from anchor_selection import compare_policies
from controlled_replay import digest


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--sample', required=True)
    ap.add_argument('--dump', type=Path, required=True)
    ap.add_argument('--anchor-start', type=int, required=True)
    ap.add_argument('--anchor-stop', type=int, required=True)
    ap.add_argument('--max-anchors', type=int, required=True)
    ap.add_argument('--max-context', type=int, default=2048)
    ap.add_argument('--threads', type=int, default=8)
    ap.add_argument('--chunk', type=int, default=32)
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    path, = scorer.select_samples(args.dump, [args.sample])
    ids, hidden, final, p = scorer.load_sample(path)
    anchors = scorer.bounded_anchors(ids, hidden, final, p, args.anchor_start,
        args.anchor_stop, max_context=args.max_context, max_anchors=args.max_anchors)
    if int(anchors[0]) != p or int(anchors[-1]) != len(ids)-6:
        raise ValueError('methodology comparison requires ALL eligible anchors of this continuation')
    if args.chunk < 1:
        raise ValueError('chunk must be positive')
    checkpoint = args.out.with_suffix('.partial.json')
    identity = dict(sample_sha256=digest(path),
        scorer_sha256=digest(Path(scorer.__file__)),
        start=int(anchors[0]),stop=int(anchors[-1])+1,chunk=args.chunk)
    correctness = []
    if checkpoint.is_file():
        saved = json.loads(checkpoint.read_text())
        if saved['identity'] != identity:
            raise ValueError('checkpoint arithmetic/input identity mismatch')
        correctness = [torch.tensor(saved['correctness'],dtype=torch.bool)]
    done = sum(len(x) for x in correctness)
    wrap, head, norm = scorer.build()
    # Reassert after imported libraries/model loading; also bound OMP/MKL in env.
    torch.set_num_threads(args.threads)
    scorer.log(f'CPU threads={torch.get_num_threads()}, resume={done}/{len(anchors)}, chunk={args.chunk}')
    for start in range(done, len(anchors), args.chunk):
        chunk = anchors[start:start+args.chunk]
        corr, logits = scorer.score_teacher_forced(wrap, head, norm, ids, hidden,
            final, p, anchors=chunk,chunk_size=args.chunk)
        correctness.append(corr)
        del logits
        temporary = checkpoint.with_suffix('.tmp')
        temporary.write_text(json.dumps(dict(identity=identity,
            correctness=torch.cat(correctness).int().tolist())))
        temporary.replace(checkpoint)
        scorer.log(f'anchors {chunk.tolist()} complete')
    corr = torch.cat(correctness)
    result = compare_policies(anchors, corr)
    result.update(sample=str(path), sample_sha256=digest(path), prompt_tokens=p,
        total_tokens=len(ids), greedy=True, correctness=corr.int().tolist(),
        scorer_sha256=identity['scorer_sha256'],chunk=args.chunk,
        scope='Only this captured p00 continuation; not the later retry13 live continuation.',
        arithmetic='AngelSpec CPU reference; teacher-forced contiguous prefixes after TF/AR equivalence gate')
    args.out.write_text(json.dumps(result, indent=2))
    scorer.assert_no_kfd()
    scorer.log({k: v for k,v in result.items() if k not in ('correctness', 'sequential_anchors', 'sequential_lengths')})


if __name__ == '__main__':
    main()
