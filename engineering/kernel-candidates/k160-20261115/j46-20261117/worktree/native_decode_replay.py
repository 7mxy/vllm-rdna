"""Bounded native decode selector replay, run only inside the owned GPU boot."""
import hashlib
import json
import os
from pathlib import Path

import torch
import vllm._custom_ops  # registers the actual native operator


def digest(values):
    return hashlib.sha256(json.dumps(values).encode()).hexdigest()


def main():
    report = {}
    for tied in (False, True):
        scores = torch.arange(4096, 0, -1, dtype=torch.float32)
        if tied:
            scores[511] = scores[512] = 3584.0
        sets, orders = set(), set()
        cases = []
        for next_n in (1, 6):
            logits = scores.repeat(next_n, 1).to('cuda')
            # 2-D explicit visibility holds the same context for all queries.
            lengths = torch.full((1, next_n), 4096, dtype=torch.int32, device='cuda')
            selected = torch.empty((next_n, 512), dtype=torch.int32, device='cuda')
            shape_sets, shape_orders = set(), set()
            for repeat in range(40):
                torch.ops._C.top_k_per_row_decode(logits, next_n, lengths,
                    selected, next_n, logits.stride(0), logits.stride(1), 512)
                for row in selected.cpu().tolist():
                    assert len(set(row)) == 512 and min(row) >= 0 and max(row) < 4096
                    if tied:
                        assert set(range(511)) <= set(row)
                        assert len(set(row) & {511, 512}) == 1
                    else:
                        assert set(row) == set(range(512))
                    shape_sets.add(digest(sorted(row)))
                    shape_orders.add(digest(row))
            sets |= shape_sets
            orders |= shape_orders
            cases.append(dict(next_n=next_n, membership_hashes=sorted(shape_sets),
                              consumption_order_hashes=sorted(shape_orders)))
        report['cutoff_tie' if tied else 'untied'] = dict(
            exact_fp32_scores=True, membership_distinct=len(sets),
            ordered_distinct=len(orders), shapes=cases)
    report['scope'] = 'native decode synthetic replay; not natural model score replay or downstream numerical qualification'
    report['membership_defect_reproduced'] = report['cutoff_tie']['membership_distinct'] > 1
    report['order_difference_reproduced'] = report['cutoff_tie']['ordered_distinct'] > 1
    (Path(os.environ['ARM_OUT']) / 'native-decode-replay.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
