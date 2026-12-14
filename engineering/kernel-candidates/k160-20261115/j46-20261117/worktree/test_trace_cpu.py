"""CPU-only tests of diagnostic trace fidelity and independent commit snapshots."""
import importlib.util
import json
from pathlib import Path
import tempfile

import torch

SOURCE = Path(__file__).parent / 'runtime/vllm/v1/worker/gpu/spec_decode/research_trace.py'
spec = importlib.util.spec_from_file_location('research_trace', SOURCE)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)

with tempfile.TemporaryDirectory(dir='/tmp/kilo') as directory:
    root = Path(directory)
    mapping = torch.tensor([1, 0])
    computed = torch.tensor([20, 10])
    total = torch.tensor([21, 11])
    assert module.snapshot_commit_before(directory, mapping, computed, total) is None
    (root / 'enabled').write_text('CPU unit test')
    before = module.snapshot_commit_before(directory, mapping, computed, total)
    assert before == dict(computed=[10, 20], total=[11, 21])
    computed += torch.tensor([1, 2])
    total += torch.tensor([1, 2])
    module.record_commit(directory, mapping, computed, torch.tensor([2, 1]),
        torch.tensor([1, 2]), torch.tensor([0, 3, 6]), total, before)
    logits = torch.tensor([[0., 2., 1.], [3., 0., 1.], [0., 1., 3.]])
    module.record_verification(directory, logits, torch.tensor([9, 1, 2]),
        torch.tensor([100, 101, 102]), torch.tensor([0, 3]), torch.tensor([1]),
        torch.tensor([[1, 0, -1]]), torch.tensor([2]))
    events = [json.loads(line) for path in root.glob('verification-*.jsonl')
              for line in path.read_text().splitlines()]
    commit, verify = events
    assert commit['records'][0]['prior_committed_kv_length'] == 10
    assert commit['records'][0]['committed_kv_length'] == 12
    row = verify['records'][0]
    assert row['accepted_output_ids'] == row['target_argmax_ids'][:2] == [1, 0]
    assert row['accepted_drafts'] == 1 and row['rejection_position'] == 1
    assert row['fallback_or_bonus'] == 0
print('CPU trace fidelity and independent pre/post snapshots PASS')
