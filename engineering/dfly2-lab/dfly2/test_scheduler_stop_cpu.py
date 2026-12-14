"""Execute the installed scheduler stop/trim methods, without importing vLLM."""

import ast
import os
from pathlib import Path
from types import SimpleNamespace as NS
import unittest

# Publication: resolve the test source from this checkout, preserving the algorithm under test.
ROOT = Path(os.environ.get('DFLY2_TEST_FORK', str(Path(__file__).resolve().parents[3]))) / 'vllm/v1/core/sched'


def functions(path, wanted):
    tree = ast.parse(path.read_text())
    nodes = [node for node in ast.walk(tree)
             if isinstance(node, ast.FunctionDef) and node.name in wanted]
    if {node.name for node in nodes} != set(wanted):
        raise AssertionError('scheduler source changed')
    return ast.Module(body=nodes, type_ignores=[])


class Request:
    def __init__(self, count=638, eos=-1, stops=()):
        self.output_token_ids = [17] * count
        self.max_tokens = 640
        self.num_computed_tokens = 657
        self.num_output_placeholders = 6
        self.pooling_params = None
        self.sampling_params = NS(eos_token_id=eos, stop_token_ids=stops,
                                  min_tokens=0, repetition_detection=None)
        self.request_id = 'A'
        self.status = 'running'

    def append_output_token_ids(self, token):
        self.output_token_ids.append(token)

    @property
    def num_output_tokens(self):
        return len(self.output_token_ids)

    @property
    def num_tokens(self):
        return 14 + self.num_output_tokens

    def is_finished(self):
        return self.status != 'running'


class SchedulerStopTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        status = NS(FINISHED_STOPPED='stop', FINISHED_LENGTH_CAPPED='length',
                    FINISHED_REPETITION='repetition')
        cls.scope = dict(Request=Request, RequestStatus=status)
        exec(compile(functions(ROOT/'utils.py', {'check_stop'}), str(ROOT/'utils.py'), 'exec'), cls.scope)
        methods = {'_update_request_with_output', '_free_blocks', '_free_request_blocks'}
        exec(compile(functions(ROOT/'scheduler.py', methods), str(ROOT/'scheduler.py'), 'exec'), cls.scope)

    def test_final_full_acceptance_trims_four_and_rolls_back_computed_state(self):
        request = Request()
        emitted, stopped = self.scope['_update_request_with_output'](
            NS(max_model_len=450560), request, [10,11,12,13,14,15])
        self.assertTrue(stopped)
        self.assertEqual(emitted, [10,11])
        self.assertEqual(request.num_output_tokens, 640)
        self.assertEqual(request.num_computed_tokens, 653)
        self.assertEqual(request.num_output_placeholders, 0)
        self.assertEqual(request.status, 'length')

    def test_eos_and_stop_tokens_trim_before_engine_output(self):
        for eos, stops in ((99, ()), (-1, (99,))):
            request = Request(count=10, eos=eos, stops=stops)
            emitted, stopped = self.scope['_update_request_with_output'](
                NS(max_model_len=450560), request, [10,99,12,13,14,15])
            self.assertTrue(stopped)
            self.assertEqual(emitted, [10,99])
            self.assertEqual(request.status, 'stop')
            self.assertEqual(request.num_computed_tokens, 653)
            self.assertEqual(request.num_output_placeholders, 0)

    def test_finished_request_blocks_freed_and_state_removed(self):
        request = Request()
        request.status = 'length'
        freed = []
        scheduler = NS(requests={'A':request}, kv_cache_manager=NS(free=lambda r:freed.append(r.request_id)),
                       _request_blocks_can_be_freed=lambda r: True)
        scheduler._free_request_blocks = lambda r:self.scope['_free_request_blocks'](scheduler,r)
        self.scope['_free_blocks'](scheduler,request)
        self.assertEqual(freed, ['A'])
        self.assertFalse(scheduler.requests)
        self.assertEqual(Request(count=0).output_token_ids, [])


if __name__ == '__main__':
    unittest.main()
