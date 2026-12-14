"""CPU-only tests of slot refill, stop admission and interval summaries."""
import threading
import unittest
from unittest.mock import patch
import json

from sustained_measure import HTTP, describe, refill


class SustainedTests(unittest.TestCase):
    def test_diagnostic_stream_preserves_usage_and_records_content_timeline(self):
        class Response:
            def __enter__(self):
                return iter([
                    b'data: {"choices":[{"text":"hello"}]}\n',
                    b'data: {"choices":[],"usage":{"prompt_tokens":2,"completion_tokens":1,"total_tokens":3}}\n',
                    b'data: [DONE]\n'])
            def __exit__(self, *args):
                return False
        with patch.object(HTTP.urllib.request, 'urlopen', return_value=Response()) as request:
            result = HTTP.stream_one('http://127.0.0.1:18320', 'test', 1, diagnostic=True)
        self.assertEqual(result['completion_tokens'], 1)
        self.assertEqual(result['content_chunks'], 1)
        self.assertEqual(result['chunk_timeline'][0]['chars'], 5)
        self.assertEqual(json.loads(request.call_args.args[0].data)['seed'], 20261129)
        self.assertEqual(result['max_content_chunk_gap_seconds'], 0)

    def test_slot_refills_before_slowest_initial_request_finishes(self):
        replacement_started = threading.Event()
        def run(index, value, gate):
            if gate:
                gate.wait(timeout=2)
            if index == 0:
                self.assertTrue(replacement_started.wait(timeout=2))
            if index == 2:
                replacement_started.set()
            return index
        self.assertEqual(refill([0, 1, 2, 3], 2, run), [0, 1, 2, 3])

    def test_admission_refusal_does_not_start_replacement(self):
        started = []
        def run(index, value, gate):
            started.append(index)
            if gate:
                gate.wait(timeout=2)
            return index
        with self.assertRaisesRegex(RuntimeError, 'owned requests drained'):
            refill(list(range(8)), 2, run, lambda: False)
        self.assertEqual(sorted(started), [0, 1])

    def test_latency_summary_reports_response_overlap_and_total_tokens(self):
        records = [dict(start_monotonic=0, first_chunk_monotonic=1,
                        finish_monotonic=5, completion_tokens=40, ttft_seconds=1,
                        max_content_chunk_gap_seconds=2),
                   dict(start_monotonic=0, first_chunk_monotonic=2,
                        finish_monotonic=4, completion_tokens=40, ttft_seconds=2,
                        max_content_chunk_gap_seconds=1)]
        row = describe(records)
        self.assertEqual(row['aggregate_tokens_per_second'], 16)
        self.assertEqual(row['peak_overlapping_response_intervals'], 2)
        self.assertEqual(row['max_content_chunk_gap_seconds'], 2)


if __name__ == '__main__':
    unittest.main()
