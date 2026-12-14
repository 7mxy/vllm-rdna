"""CPU/header-only DFly2 storage inventory; estimates are not VRAM readings."""

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path

from safetensors import safe_open


def category(name):
    if '.ffn.experts.' in name:
        return 'routed_expert_scales' if name.endswith('.scale') else 'routed_expert_packed_fp4'
    if '.ffn.shared_experts.' in name:
        return 'shared_experts'
    if '.ffn.gate.' in name:
        return 'router'
    if '.attn.' in name:
        return 'attention'
    if '.hidden_correction.' in name:
        return 'hidden_correction'
    if '.mtp_fusion.' in name:
        return 'mtp_fusion'
    return 'other_dense_norm_correction'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('/opt/deepseek-v41/dfly2-data/DS-V4.1-Flash-DFly2-B6'))
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    index = json.loads((args.root/'model.safetensors.index.json').read_text())['weight_map']
    by_shard = defaultdict(list)
    for name, shard in index.items():
        by_shard[shard].append(name)
    totals, tensors = defaultdict(int), defaultdict(int)
    largest = []
    sizes = {'I8':1, 'U8':1, 'F8_E8M0':1, 'BF16':2, 'F16':2, 'F32':4, 'I32':4}
    for shard, names in by_shard.items():
        with safe_open(args.root/shard, framework='numpy') as handle:
            for name in names:
                view = handle.get_slice(name)
                shape, dtype = view.get_shape(), view.get_dtype()
                size = math.prod(shape)*sizes[dtype]
                group = category(name)
                totals[group] += size
                tensors[group] += 1
                if '.ffn.experts.' not in name:
                    largest.append(dict(name=name, shape=shape, dtype=dtype, bytes=size))
    estimate = {group:size/(4 if group.startswith('routed_expert') or group=='shared_experts' else 1)
                for group,size in totals.items()}
    total = sum(estimate.values())
    result = dict(checkpoint_bytes=dict(totals), tensor_counts=dict(tensors),
        estimated_bytes_per_rank=estimate, estimated_GiB_per_rank=total/2**30,
        largest_nonexpert_tensors=sorted(largest,key=lambda x:x['bytes'],reverse=True)[:20],
        idealized_expert_weight_only_iq3_saving_GiB_per_rank=estimate['routed_expert_packed_fp4']/4/2**30,
        idealized_expert_weight_only_iq2_saving_GiB_per_rank=estimate['routed_expert_packed_fp4']/2/2**30,
        limitations=['Assumes balanced EP4 and shared-expert TP4, replicated AngelSpec '
                     'dense/attention/correction tensors. Verify against actual native '
                     'parameter inventories before relying on this estimate.',
                     'Does not count workspace, transformed duplicates, allocator reserved '
                     'memory, KV, or native allocations; IQ estimates exclude metadata '
                     'and are not acceptance/performance-qualified candidates.'])
    args.out.write_text(json.dumps(result,indent=2))
    print(json.dumps({k:v for k,v in result.items() if k!='largest_nonexpert_tensors'},indent=2))


if __name__ == '__main__':
    main()
