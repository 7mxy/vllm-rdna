import json
import io
from pathlib import Path
import tempfile
import runpy
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np

import torch
from torch import nn

from live_replay import LiveReplay, trace_target, _TARGET_COUNTS
from scripts.audit_live_capture import audit
from scripts.compare_target_traces import compare, exact


class ReplayTest(unittest.TestCase):
    def test_target_comparator_is_bitwise_and_checks_identity(self):
        self.assertFalse(exact(torch.tensor([0.]), torch.tensor([-0.])))
        self.assertTrue(exact(torch.tensor(2.), torch.tensor(2.)))
        meta = dict(positions=torch.tensor([14]), input_ids=torch.tensor([23]), num_tokens=1)
        left = dict(metadata=meta, operations={'layer0': {'inputs':torch.ones(1,2), 'output':torch.ones(1,2)}})
        right = dict(metadata=dict(meta, num_tokens=6), operations={'layer0': {'inputs':torch.ones(1,2), 'output':torch.tensor([[1.,2.]])}})
        result = compare(left, right)
        self.assertEqual(result['first_difference']['operation'], '/layer0/output')
        self.assertTrue(result['overlapping_input_tokens_equal'])
        left['metadata'] = dict(meta,positions=torch.tensor([14,15]),input_ids=torch.tensor([23,24]))
        right['metadata'] = dict(meta,positions=torch.tensor([14,15]),input_ids=torch.tensor([23,25]))
        self.assertFalse(compare(left,right)['overlapping_input_tokens_equal'])
        left['metadata'] = meta
        right['metadata'] = dict(meta, input_ids=torch.tensor([24]))
        with self.assertRaisesRegex(ValueError, 'do not match'):
            compare(left, right)

    def test_serial_driver_runs_matched_request_after_parity_failure(self):
        with tempfile.TemporaryDirectory(dir='/tmp/kilo') as root:
            root = Path(root)
            replay = root / 'run' / 'replay'
            replay.mkdir(parents=True)
            (root / 'unit.log').write_text(f'DFLY2_PHASE2_RUN={root / "run"}\n')
            state = dict(completed=False, after_polls=0)
            def urlopen(request, timeout):
                if request.full_url.endswith('/metrics'):
                    if state['completed']:
                        state['after_polls'] += 1
                    n = int(state['completed'] and state['after_polls'] >= 3)
                    text = '\n'.join(f'{name}{{engine="0"}} {value}' for name, value in (
                        ('vllm:num_requests_running', 0), ('vllm:num_requests_waiting', 0),
                        ('vllm:spec_decode_num_drafts_total', n*300),
                        ('vllm:spec_decode_num_draft_tokens_total', n*1500),
                        ('vllm:spec_decode_num_accepted_tokens_total', n*339),
                        ('vllm:generation_tokens_total', n*640)))
                    return io.BytesIO(text.encode())
                self.assertTrue((replay / 'armed').is_file())
                state['completed'] = True
                return io.BytesIO(json.dumps(dict(usage={'completion_tokens':640},
                    choices=[dict(token_ids=[6,7]+[8]*638)])).encode())
            def parity(command, **kwargs):
                out = Path(command[command.index('--out') + 1])
                out.mkdir()
                (out / 'result.json').write_text(json.dumps({'numerical_smoke_gate':'fail'}))
                return SimpleNamespace(returncode=0)
            class Sample:
                def __enter__(self):
                    return self
                def __exit__(self, *args):
                    pass
                def get_tensor(self, key):
                    return np.array([1] if key == 'prompt_len' else [5,6,7])
            driver = Path(__file__).parent / 'launch/driver_replay.py'
            result = root / 'result.json'
            with patch('sys.argv', [str(driver), 'http://127.0.0.1:1', str(result)]), \
                 patch('urllib.request.urlopen', side_effect=urlopen), \
                 patch('subprocess.run', side_effect=parity), \
                 patch('safetensors.safe_open', return_value=Sample()), \
                 patch('time.sleep'), self.assertRaises(SystemExit) as exc:
                runpy.run_path(str(driver), run_name='__main__')
            self.assertEqual(exc.exception.code, 6)
            saved = json.loads(result.read_text())
            self.assertEqual(saved['matched']['counters']['vllm:generation_tokens_total'], 640)
            self.assertTrue(saved['matched']['offline_prefix_token_ids_equal'])
            self.assertFalse((replay / 'armed').exists())
            self.assertGreaterEqual(state['after_polls'], 4)

    def test_target_trace_is_armed_bounded_and_first_row_only(self):
        target = nn.Module()
        target.model = nn.Module()
        target.model.layers = nn.ModuleList([nn.Linear(2, 2, bias=False)])
        batch = SimpleNamespace(num_tokens=2, num_reqs=1, req_ids=['cmpl-test'],
            input_ids=torch.tensor([1, 2]),
            positions=torch.tensor([4, 5]), query_start_loc=torch.tensor([0, 2]),
            idx_mapping=torch.tensor([0]), seq_lens=torch.tensor([6]))
        _TARGET_COUNTS.clear()
        with tempfile.TemporaryDirectory(dir='/tmp/kilo') as root, patch.dict('os.environ', DFLY2_REPLAY_DIR=root):
            with trace_target(target, batch):
                target.model.layers[0](torch.ones(2, 2))
            self.assertFalse(list(Path(root).glob('*.pt')))
            (Path(root) / 'armed').touch()
            for _ in range(4):
                with trace_target(target, batch):
                    target.model.layers[0](torch.ones(2, 2))
            paths = list(Path(root).glob('target-*.pt'))
            self.assertEqual(len(paths), 3)
            saved = torch.load(paths[0], weights_only=True)
            self.assertEqual(saved['operations']['model.layers.0'][0]['output'].shape, (1, 2))
            self.assertFalse(target.model.layers[0]._forward_hooks)

    def test_explicit_arm_budget_clones_and_cleanup(self):
        model = nn.Module()
        model.layers = nn.ModuleList([])
        model.norm = nn.Identity()
        core = SimpleNamespace(model=model)
        with tempfile.TemporaryDirectory(dir='/tmp/kilo') as root:
            recorder = LiveReplay(root)
            value = torch.tensor([[1.0, 2.0]])
            payload = dict(generation=7, value=value)
            self.assertIsNone(recorder.begin(core, payload, [2], [4]))
            (Path(root) / 'armed').touch()
            recording = recorder.begin(core, payload, [2], [4])
            model.norm(value)
            value.fill_(99)
            recorder.finish(recording, torch.tensor([[3, 4]]))
            saved = torch.load(Path(root) / 'draft-7-partial.pt', weights_only=True)
            self.assertEqual(saved['inputs']['value'].tolist(), [[1., 2.]])
            self.assertEqual(saved['activations']['norm'][0]['output'].tolist(), [[1., 2.]])
            self.assertFalse(model.norm._forward_hooks)
            recording = recorder.begin(core, payload, [2], [4])
            recorder.finish(recording, None)
            self.assertFalse(model.norm._forward_hooks)
            self.assertIsNone(recorder.begin(core, payload, [2], [4]))
            self.assertIsNone(recorder.begin(core, payload, [1], [0]))

    def test_nonzero_rank_does_not_capture(self):
        with tempfile.TemporaryDirectory(dir='/tmp/kilo') as root:
            (Path(root) / 'armed').touch()
            with patch('torch.distributed.is_initialized', return_value=True), patch('torch.distributed.get_rank', return_value=1):
                self.assertIsNone(LiveReplay(root).begin(None, {}, [6], [0]))

    def test_audit_separates_prefill_and_speculative_rows(self):
        def line(gen, sampled, rejected):
            return 'DFLY2_ITER ' + json.dumps(dict(generation=gen, sampled=sampled,
                rejected=rejected, active=[True] * len(sampled), proposals=[[1]*5] * len(sampled)))
        first = line(2, [3], [3])
        result = audit([line(1, [6], [0]), 'Application startup complete.',
                        first, first, line(3, [1, 1], [5, 0])])
        self.assertEqual(result['generations'], 2)
        self.assertEqual(result['emitted_tokens'], 5)
        self.assertEqual(result['accepted_prefix_tokens'], 2)
        self.assertEqual(result['speculative_request_iterations'], 2)
        self.assertEqual(result['non_speculative_emitted_tokens'], 1)
        self.assertEqual(result['target_tokens_inferred'], 3)
        self.assertEqual(result['proposed_tokens_inferred_from_sampled_plus_rejected'], 10)
