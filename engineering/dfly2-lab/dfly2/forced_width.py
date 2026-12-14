"""Diagnostic-only proposal input replay; the target verifier is untouched."""

from functools import wraps
import hashlib
import inspect
import json
import os
from pathlib import Path

import torch


def load_plan(path, expected):
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise RuntimeError('forced proposal plan source drift')
    plan = json.loads(raw)
    if plan.get('schema') != 1 or set(plan['entries']) != {'14','15'}:
        raise ValueError('unsupported forced width plan')
    return plan


def wrap_propose(original, plan, root):
    signature = inspect.signature(original)
    marker = Path(root)/'armed'
    @wraps(original)
    def propose(*args, **kwargs):
        result = original(*args, **kwargs)
        if not marker.is_file():
            return result
        call = signature.bind(*args, **kwargs)
        call.apply_defaults()
        args = call.arguments
        if args.get('dummy_run', False) or args.get('is_profile',False):
            return result
        batch = args['input_batch']
        if batch.num_reqs != 1:
            raise RuntimeError('forced width replay requires isolated C1')
        if not isinstance(result, torch.Tensor) or result.ndim != 2:
            raise RuntimeError('unexpected stock drafter output')
        depth = args.get('num_speculative_tokens')
        depth = result.shape[1] if depth is None else depth
        if depth == 0:
            return result
        state = batch.idx_mapping[:1].long()
        temperature = args['temperature'].reshape(-1).index_select(0,state)
        if bool((temperature != 0).any()):
            raise RuntimeError('forced proposals allowed only for greedy verifier')
        # Sampler counts are already packed request order. Only temperature
        # and last_sampled use persistent request-state slot indices.
        rejected = args['num_rejected'].reshape(-1)[:batch.num_reqs]
        source = int(batch.query_start_loc[1]-rejected[0]-1)
        if not 0 <= source < batch.num_tokens:
            raise RuntimeError('invalid forced replay source row')
        anchor = int(batch.positions[source])+1
        entry = plan['entries'].get(str(anchor))
        if entry is None:
            return result
        bonus = int(args['last_sampled'].reshape(-1).index_select(0,state)[0])
        if bonus != entry['bonus'] or depth > len(entry['proposals']):
            raise RuntimeError('forced replay bonus/width does not match target authority')
        if anchor == 14 and (batch.positions[:batch.num_tokens].tolist() != list(range(14))
                            or batch.input_ids[:batch.num_tokens].tolist() != plan['prompt']):
            raise RuntimeError('forced replay prompt/history mismatch')
        if anchor == 15:
            previous = plan['entries']['14']
            expected = [previous['bonus']]+previous['proposals']
            if (int(batch.positions[0]) != 14
                    or batch.input_ids[:batch.num_tokens].tolist() != expected[:batch.num_tokens]):
                raise RuntimeError('forced replay preceding verification inputs mismatch')
        forced = result.clone()
        forced[0,:depth] = torch.tensor(entry['proposals'][:depth],dtype=result.dtype,device=result.device)
        print('DFLY2_FORCED_PROPOSALS '+json.dumps(dict(request_ids=list(batch.req_ids),
              anchor=anchor,bonus=bonus,width=depth,proposals=forced[0,:depth].tolist())),flush=True)
        return forced
    return propose


def install(speculator):
    path = os.environ.get('DFLY2_FORCE_PROPOSALS')
    if not path:
        return
    if speculator is None or os.environ.get('DFLY2_CONTROL') != '1':
        raise RuntimeError('forced replay requires explicit stock control arm')
    plan = load_plan(path,os.environ['DFLY2_FORCE_PROPOSALS_SHA256'])
    speculator.propose = wrap_propose(speculator.propose,plan,os.environ['DFLY2_REPLAY_DIR'])
