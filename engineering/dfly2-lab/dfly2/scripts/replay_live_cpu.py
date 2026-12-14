"""Replay bounded live inputs through the unmodified AngelSpec CPU model."""

import argparse
import json
from pathlib import Path
import sys

# score_dfly2 disables every HIP initialization path before model construction.
import score_dfly2 as reference
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from draft_core import CompactLayer, DFly2Core
from live_replay import clone_tensors


def tensor_items(value, path=''):
    if isinstance(value, torch.Tensor):
        yield path, value
    elif isinstance(value, dict):
        for key, item in value.items():
            yield from tensor_items(item, path + '/' + str(key))
    elif isinstance(value, (list, tuple)):
        for key, item in enumerate(value):
            yield from tensor_items(item, path + '/' + str(key))


def compare(native, cpu):
    report = []
    cpu_values = dict(tensor_items(cpu))
    for name, expected in tensor_items(native):
        actual = cpu_values.get(name)
        if actual is None or expected.shape != actual.shape:
            report.append(dict(path=name, shape_mismatch=True))
            continue
        error = actual.float() - expected.float()
        report.append(dict(path=name, shape=list(expected.shape),
                           native_dtype=str(expected.dtype), cpu_dtype=str(actual.dtype),
                           equal_after_native_rounding=torch.equal(expected, actual.to(expected.dtype)),
                           max_abs=float(error.abs().max()) if error.numel() else 0,
                           rms=float(error.square().mean().sqrt()) if error.numel() else 0))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('captures', nargs='+', type=Path)
    parser.add_argument('--response', type=Path)
    parser.add_argument('--request', type=Path)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--threads', type=int, default=16)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    wrap, head, _ = reference.build()
    reference.assert_no_kfd()
    target_ids = None
    if args.response and args.request:
        target_ids = json.loads(args.response.read_text())['choices'][0]['token_ids']
        prompt_len = len(json.loads(args.request.read_text())['prompt'])
    reports = []
    for path in args.captures:
        sample = torch.load(path, map_location='cpu', weights_only=True)
        data = sample['inputs']
        model = wrap.draft_model
        head_scores = []
        def project(x):
            logits = F.linear(x, head)
            values, indices = logits.topk(32, dim=-1)
            head_scores.append(dict(ids=indices.tolist(), values=values.tolist()))
            return logits
        core = DFly2Core(model, head=project,
                         mask_token_id=data['mask_token_id'],
                         correction_source=data['correction_source']).eval()
        observed, handles = {}, []
        for name, module in model.named_modules():
            if name in sample['activations']:
                def hook(_module, inputs, output, name=name):
                    observed.setdefault(name, []).append(dict(
                        inputs=clone_tensors(inputs), output=clone_tensors(output)))
                handles.append(module.register_forward_hook(hook))
        layers = [CompactLayer(x[0].float(), x[1], x[2]) for x in data['layers']]
        try:
            with torch.inference_mode():
                proposals = core(data['bonus'], data['anchors'], data['active'],
                                 data['normalized_hidden'].float(), layers,
                                 depth=data['depth'])
        finally:
            for handle in handles:
                handle.remove()
        differences = compare(sample['activations'], observed)
        report = dict(path=str(path), generation=data['generation'],
                      transition=sample['transition'], native=sample['proposals'].tolist(),
                      cpu=proposals.tolist(), identical=torch.equal(sample['proposals'], proposals),
                      cpu_head_top32=head_scores,
                      activation_comparison=differences,
                      limitations=['CPU reference uses FP32 arithmetic; native BF16 and split-K '
                                   'FP16 reductions are not expected to be bitwise identical.'])
        if target_ids is not None:
            anchor = int(data['anchors'][0])
            expected = target_ids[anchor + 1 - prompt_len:anchor + 1 - prompt_len + data['depth']]
            def leading(tokens):
                return next((i for i, (x, y) in enumerate(zip(tokens, expected)) if x != y),
                            min(len(tokens), len(expected)))
            report.update(target_future=expected,
                          native_accepted_prefix=leading(report['native'][0]),
                          cpu_accepted_prefix=leading(report['cpu'][0]))
        reports.append(report)
        args.out.write_text(json.dumps(reports, indent=2))
        print(json.dumps({k: v for k, v in report.items()
                          if k not in ('activation_comparison', 'cpu_head_top32')}), flush=True)
    reference.assert_no_kfd()


if __name__ == '__main__':
    main()
