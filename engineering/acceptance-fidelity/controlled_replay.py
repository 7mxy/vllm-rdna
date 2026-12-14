#!/usr/bin/env python3
"""CPU-only identical-live-input replay and surgical recorded-boundary swaps.

Uses AngelSpec modules directly, not the deployed DFly2Core orchestrator. Native
outputs are immutable recorded evidence, not an emulation of GPU arithmetic.
"""
import argparse
import hashlib
import json
from pathlib import Path

import autoregressive_scorer as reference  # blocks HIP before importing torch
import torch
import torch.nn.functional as F

LAB = Path('/opt/deepseek-v41/lab/dfly2')
CAPTURES = LAB / 'results/phase2-dfly2-5-_ptl3zys/replay'
WINDOW = Path('/opt/deepseek-v41/kernels/kp_v41/arm0/out/20261213T172720Z')
SAMPLES = ('draft-47-zero.pt', 'draft-48-zero.pt', 'draft-49-partial.pt',
           'draft-51-partial.pt', 'draft-57-full.pt', 'draft-67-full.pt')


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def tensors(value, path=''):
    if isinstance(value, torch.Tensor):
        yield path, value
    elif isinstance(value, dict):
        for key, item in value.items():
            yield from tensors(item, path + '/' + str(key))
    elif isinstance(value, (tuple, list)):
        for key, item in enumerate(value):
            yield from tensors(item, path + '/' + str(key))


def prefix(pred, target):
    if len(pred) != len(target):
        raise ValueError('incomplete target continuation')
    return next((i for i, (x, y) in enumerate(zip(pred, target)) if x != y), len(pred))


def clone(value):
    if isinstance(value, torch.Tensor):
        return value.detach().clone()
    if isinstance(value, (tuple, list)):
        return [clone(x) for x in value]
    if value is None:
        return None
    raise TypeError(type(value))


def difference(expected, actual):
    if expected.shape != actual.shape:
        return dict(shape_mismatch=[list(expected.shape), list(actual.shape)])
    e = actual.float() - expected.float()
    return dict(shape=list(expected.shape), native_dtype=str(expected.dtype),
                reference_dtype=str(actual.dtype),
                equal_after_native_rounding=torch.equal(expected, actual.to(expected.dtype)),
                max_abs=float(e.abs().max()) if e.numel() else 0.,
                rms=float(e.square().mean().sqrt()) if e.numel() else 0.)


def load_capture(name):
    if name not in SAMPLES:
        raise ValueError('select an explicitly inventoried capture')
    path = CAPTURES / name
    sample = torch.load(path, map_location='cpu', weights_only=True)
    request = json.loads((WINDOW / 'matched-request.json').read_text())
    response = json.loads((WINDOW / 'matched-response.json').read_text())
    data = sample['inputs']
    anchor = int(data['anchors'][0])
    p = len(request['prompt'])
    tokens = response['choices'][0]['token_ids']
    if int(data['bonus'][0]) != tokens[anchor - p]:
        raise ValueError('anchor token does not match captured continuation')
    if data['request_ids'] != [response['id'] + '-0']:
        raise ValueError('request provenance mismatch')
    target = tokens[anchor + 1 - p:anchor + 1 - p + data['depth']]
    if len(target) != data['depth']:
        raise ValueError('missing target labels')
    return sample, target, dict(path=str(path), sha256=digest(path), anchor=anchor,
        prompt_tokens=p, target=target, request_sha256=digest(WINDOW / 'matched-request.json'),
        response_sha256=digest(WINDOW / 'matched-response.json'),
        inputs={k: dict(shape=list(v.shape), dtype=str(v.dtype))
                for k, v in tensors(data)},
        transition_semantics='previous verification transition; not this proposal acceptance')


@torch.inference_mode()
def replay(model, head, sample, target, substitution=None, teacher=False):
    data = sample['inputs']
    native = sample['activations']
    observed, handles, calls = {}, [], {}
    # Hook selected boundaries and optionally substitute just one recorded output.
    for name, module in model.named_modules():
        if name not in native:
            continue
        def hook(_module, inputs, output, name=name):
            idx = calls.get(name, 0)
            calls[name] = idx + 1
            observed.setdefault(name, []).append(clone(output))
            if substitution == name:
                saved = native[name][idx]['output']
                if not isinstance(saved, torch.Tensor) or saved.shape != output.shape:
                    raise ValueError('incompatible substitution ' + name)
                return saved.to(dtype=output.dtype)
        handles.append(module.register_forward_hook(hook))
    try:
        bonus = data['bonus'].long()
        slots = torch.arange(6)
        positions = data['anchors'][:, None] + slots
        ids = torch.where(slots == 0, bonus[:, None], data['mask_token_id'])
        embedding = model.embed_tokens(ids)
        delta = model.mtp_fusion(embedding[:, :1], data['normalized_hidden'].float()[:, None], 6)
        noise = embedding + delta[:, 0]
        layers = data['layers']
        latents = [x[0].float() for x in layers]
        indices = [x[1] for x in layers]
        hidden = model(draft_input_ids=None, context_feature=None,
            draft_position_ids=positions, context_position_ids=None,
            noise_embedding=noise, sparse_kv_indices=indices, context_latents=latents)
        source = data['correction_source']
        context = dict(latent=latents[source], indices=layers[source][2],
                       position_ids=positions, block_size=6)
        prev = torch.full_like(ids, data['mask_token_id'])
        prev[:, :2] = bonus[:, None]
        proposals, scores = [], []
        for slot in range(1, data['depth'] + 1):
            corrected = model.hidden_correction(hidden, model.embed_tokens(prev), context=context)
            logits = F.linear(corrected[:, slot], head)
            # A distinct controlled projection rounding test; not native GEMM.
            if substitution == 'projection_bf16_round':
                logits = logits.bfloat16().float()
            token = logits.argmax(-1)
            values, top = logits.topk(10, dim=-1)
            proposals.append(int(token[0]))
            scores.append(dict(top10_ids=top[0].tolist(), top10_logits=values[0].tolist(),
                margin=float(values[0, 0]-values[0, 1]), target_logit=float(logits[0, target[slot-1]])))
            if slot < data['depth']:
                prev[:, slot + 1] = target[slot-1] if teacher else token
        comparisons = {}
        for name, outputs in observed.items():
            comparisons[name] = []
            for i, out in enumerate(outputs):
                expected = dict(tensors(native[name][i]['output']))
                comparisons[name].append({p: difference(expected[p], value)
                                          for p, value in tensors(out)})
        return dict(proposals=proposals, accepted_prefix=prefix(proposals, target),
                    scores=scores, boundaries=comparisons)
    finally:
        for handle in handles:
            handle.remove()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--capture', action='append', required=True, choices=SAMPLES)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--inventory-only', action='store_true')
    ap.add_argument('--substitutions', action='store_true')
    ap.add_argument('--threads', type=int, default=8)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    loaded = [load_capture(name) for name in args.capture]
    result = dict(inputs=[x[2] for x in loaded], replays=[], limitations=[
        'Native full-vocabulary logits were not captured; reference logits and recorded native proposals are available.',
        'Substitutions splice recorded native outputs into reference downstream arithmetic, not rerun native kernels.',
        'Recorded correction calls after a feedback divergence used a different previous-token history; only the common-prefix calls are causal controls.',
        'Raw FP8 cache bytes were not saved; reconstruction provenance cannot be independently substituted from these captures.',
        'Capture transition labels describe the preceding verification, not acceptance of current proposals.'])
    sources = [Path(reference.ANGEL_CFG), Path(reference.DRAFT)/'config.json',
               Path(reference.DRAFT)/'model.safetensors.index.json',
               LAB/'draft_core.py', LAB/'fork_model.py', Path(__file__),
               Path(reference.__file__), CAPTURES.parent/'preflight.json']
    result['source_sha256_current'] = {str(path): digest(path) for path in sources}
    args.out.write_text(json.dumps(result, indent=2))
    if args.inventory_only:
        print(json.dumps(result, indent=2))
        return
    wrap, head, _ = reference.build()
    reference.assert_no_kfd()
    model = wrap.draft_model
    for sample, target, meta in loaded:
        native = sample['proposals'][0].tolist()
        baseline = replay(model, head, sample, target)
        teacher = replay(model, head, sample, target, teacher=True)
        row = dict(path=meta['path'], native_proposals=native,
            native_accepted_prefix=prefix(native, target), reference=baseline,
            teacher=teacher, substitutions={})
        row['proposal_agreement'] = [a == b for a, b in zip(native, baseline['proposals'])]
        row['accepted_prefix_delta_reference_minus_native'] = baseline['accepted_prefix'] - row['native_accepted_prefix']
        if baseline['accepted_prefix'] != teacher['accepted_prefix']:
            raise AssertionError('TF/AR prefix mismatch on identical captured inputs')
        if args.substitutions and native != baseline['proposals']:
            names = ['mtp_fusion'] + [f'layers.{i}.{suffix}' for i in range(3)
                    for suffix in ('self_attn', 'mlp')] + ['hidden_correction', 'projection_bf16_round']
            for name in names:
                if name in sample['activations'] or name == 'projection_bf16_round':
                    row['substitutions'][name] = replay(model, head, sample, target, substitution=name)
        result['replays'].append(row)
        args.out.write_text(json.dumps(result, indent=2))
        print(json.dumps(dict(path=meta['path'], native=native,
            reference=baseline['proposals'], target=target,
            native_prefix=row['native_accepted_prefix'], reference_prefix=baseline['accepted_prefix'],
            substitutions={k: dict(proposals=v['proposals'], prefix=v['accepted_prefix'])
                           for k, v in row['substitutions'].items()})), flush=True)
    reference.assert_no_kfd()


if __name__ == '__main__':
    main()
