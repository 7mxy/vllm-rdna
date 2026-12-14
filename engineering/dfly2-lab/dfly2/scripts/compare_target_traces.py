"""CPU-only exact first-row comparison of matched target operation traces."""

import argparse
import json
from pathlib import Path

import torch


def tensors(value, path=''):
    if isinstance(value, torch.Tensor):
        yield path, value
    elif isinstance(value, dict):
        for name, item in value.items():
            yield from tensors(item, path + '/' + str(name))
    elif isinstance(value, (tuple, list)):
        for name, item in enumerate(value):
            yield from tensors(item, path + '/' + str(name))


def exact(left, right):
    return (left.shape == right.shape and left.dtype == right.dtype
            and torch.equal(left.reshape(-1).contiguous().view(torch.uint8),
                            right.reshape(-1).contiguous().view(torch.uint8)))


def compare(left, right):
    lm, rm = left['metadata'], right['metadata']
    if not (torch.equal(lm['positions'][:1], rm['positions'][:1])
            and torch.equal(lm['input_ids'][:1], rm['input_ids'][:1])):
        raise ValueError('trace first-row token/position do not match')
    differences = []
    common = 0
    right_tensors = dict(tensors(right['operations']))
    for name, a in tensors(left['operations']):
        b = right_tensors.get(name)
        if b is None:
            differences.append(dict(operation=name, missing=True))
            continue
        common += 1
        if not exact(a, b):
            difference = dict(operation=name, left_shape=list(a.shape),
                              right_shape=list(b.shape), left_dtype=str(a.dtype),
                              right_dtype=str(b.dtype))
            if a.shape == b.shape:
                error = b.float() - a.float()
                difference.update(max_abs=float(error.abs().max()) if error.numel() else 0,
                                  rms=float(error.square().mean().sqrt()) if error.numel() else 0)
            differences.append(difference)
    overlap = min(len(lm['input_ids']),len(rm['input_ids']))
    return dict(position=int(lm['positions'][0]), token=int(lm['input_ids'][0]),
                overlapping_input_tokens_equal=torch.equal(lm['input_ids'][:overlap],rm['input_ids'][:overlap]),
                overlapping_positions_equal=torch.equal(lm['positions'][:overlap],rm['positions'][:overlap]),
                left_num_tokens=lm['num_tokens'], right_num_tokens=rm['num_tokens'],
                compared_tensor_boundaries=common,
                first_difference=next((x for x in differences if not x.get('missing')), None),
                differences=differences,
                limitations=['Only first-row operation boundaries are compared. Matching '
                             'token/position alone does not prove identical preceding KV/history; '
                             'use the matched driver request and response receipts too.'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('left', type=Path)
    parser.add_argument('right', type=Path, nargs='?')
    parser.add_argument('--inventory', action='store_true')
    parser.add_argument('--responses', action='store_true')
    parser.add_argument('--require-overlap', action='store_true')
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    if args.responses:
        if args.right is None:
            parser.error('two response files required')
        left = json.loads(args.left.read_text())['choices'][0]
        right = json.loads(args.right.read_text())['choices'][0]
        def first_difference(a, b):
            return next((i for i,(x,y) in enumerate(zip(a,b)) if x!=y),
                        min(len(a),len(b)) if len(a)!=len(b) else None)
        result = dict(left_tokens=len(left['token_ids']), right_tokens=len(right['token_ids']),
            token_ids_equal=left['token_ids']==right['token_ids'],
            first_token_difference=first_difference(left['token_ids'],right['token_ids']),
            logprobs_equal=left['logprobs']==right['logprobs'],
            first_selected_logprob_difference=first_difference(
                left['logprobs']['token_logprobs'],right['logprobs']['token_logprobs']))
    elif args.inventory:
        trace = torch.load(args.left, map_location='cpu', weights_only=True)
        metadata = trace['metadata']
        result = dict(path=str(args.left),
            metadata={key: value.tolist() if isinstance(value, torch.Tensor) else value
                      for key, value in metadata.items()},
            operation_order=list(trace['operations']),
            tensor_boundaries=sum(1 for _ in tensors(trace['operations'])))
    else:
        if args.right is None:
            parser.error('right trace required unless --inventory')
        result = compare(torch.load(args.left, map_location='cpu', weights_only=True),
                         torch.load(args.right, map_location='cpu', weights_only=True))
        if args.require_overlap and not (result['overlapping_input_tokens_equal'] and result['overlapping_positions_equal']):
            raise ValueError('overlapping target verification inputs differ')
    args.out.write_text(json.dumps(result, indent=2))
    print(json.dumps({k: v for k, v in result.items() if k != 'differences'}, indent=2))
