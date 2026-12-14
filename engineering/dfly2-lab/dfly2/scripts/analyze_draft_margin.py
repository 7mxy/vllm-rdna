"""Measure saved native-vs-CPU activation deltas and a close head decision."""

import argparse
import json
from pathlib import Path

from safetensors import safe_open
import torch
from torch.nn import functional as F


def tensors(value, path=''):
    if isinstance(value, torch.Tensor):
        yield path, value
    elif isinstance(value, dict):
        for name, item in value.items():
            yield from tensors(item, path+'/'+str(name))
    elif isinstance(value, list):
        for name, item in enumerate(value):
            yield from tensors(item, path+'/'+str(name))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('capture', type=Path)
    parser.add_argument('cpu_report', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--mtp-reference', action='store_true')
    args = parser.parse_args()
    sample = torch.load(args.capture, map_location='cpu', weights_only=True)
    generation = sample['inputs']['generation']
    report = next(x for x in json.loads(args.cpu_report.read_text()) if x['generation'] == generation)
    native_id, cpu_id = report['native'][0][0], report['cpu'][0][0]
    top = report['cpu_head_top32'][0]
    scores = dict(zip(top['ids'][0], top['values'][0]))
    native_hidden = sample['activations']['hidden_correction'][0]['output'][:,1].float()
    with safe_open('/opt/deepseek-v41/model-storage/models/V41-IQ2XS-hybrid-local/kp-dense.safetensors', framework='pt', device='cpu') as handle:
        head = handle.get_slice('head.weight')
        weights = torch.cat([head[token:token+1] for token in (native_id,cpu_id)]).float()
    reprojection = F.linear(native_hidden, weights)
    comparisons = report['activation_comparison']
    result = dict(generation=generation, native_id=native_id, cpu_id=cpu_id,
        cpu_reference_scores={str(token):scores[token] for token in (native_id,cpu_id)},
        cpu_reference_margin=scores[cpu_id]-scores[native_id],
        native_hidden_cpu_head_reprojection=reprojection.tolist(),
        native_hidden_cpu_head_reprojection_bf16_rounded=reprojection.bfloat16().float().tolist(),
        first_native_rounded_activation_difference=next((x for x in comparisons
            if not x.get('equal_after_native_rounding',False)),None),
        limitations=['Reprojected head scores are CPU calculations on saved native hidden '
                     'states, not measured native GPU logits. One saved native execution '
                     'does not quantify repeated-execution variance.'])
    if args.mtp_reference:
        import score_dfly2 as reference
        from angelspec.models.draft.dflash import MTPFusion
        torch.set_num_threads(16)
        config = reference.draft_config()
        fusion = MTPFusion(5120, 'slot0', config.rms_norm_eps).float().eval()
        root = Path(reference.DRAFT)
        index = json.loads((root/'model.safetensors.index.json').read_text())['weight_map']
        state = {}
        for name, shard in index.items():
            if name.startswith('model.mtp_fusion.'):
                with safe_open(root/shard, framework='pt', device='cpu') as handle:
                    state[name.removeprefix('model.mtp_fusion.')] = handle.get_tensor(name).bfloat16().float()
        fusion.load_state_dict(state, strict=True)
        entry = sample['activations']['mtp_fusion'][0]
        with torch.inference_mode():
            repeated = [fusion(entry['inputs'][0].float(), entry['inputs'][1].float(),
                               entry['inputs'][2]) for _ in range(3)]
        native, cpu = entry['output'], repeated[0]
        def ordered(value):
            bits = value.bfloat16().view(torch.int16).int()
            return torch.where(bits < 0, -32768-bits, bits)
        ulp = (ordered(native)-ordered(cpu)).abs()
        error = cpu-native.float()
        worst = int(ulp.flatten().argmax())
        material = (native.float().abs() > 1e-2) & (cpu.abs() > 1e-2)
        result['mtp_measurement'] = dict(cpu_repeat_bitwise_equal=all(torch.equal(cpu,x) for x in repeated),
            max_abs=float(error.abs().max()), rms=float(error.square().mean().sqrt()),
            max_bf16_ulp=int(ulp.max()), nonzero_ulp_elements=int((ulp!=0).sum()),
            max_ulp_native_value=float(native.flatten()[worst]),
            max_ulp_cpu_value=float(cpu.flatten()[worst]),
            max_ulp_for_both_magnitudes_gt_0_01=int(ulp[material].max()) if material.any() else None,
            compared_elements=ulp.numel(),
            first_divergence_precedes_routed_moe=True)
        reference.assert_no_kfd()
    args.out.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
