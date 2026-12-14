"""CPU-only regression tests for content-versus-token diagnostic accounting."""
import json
import unittest
from unittest.mock import patch

from sustained_measure import HTTP
from token_event_probe import gap_summary


class TokenEventTests(unittest.TestCase):
    def test_empty_text_tokens_count_as_generation_inside_content_gap(self):
        row = dict(all_choice_timeline=[
            dict(offset_seconds=1, chars=1, token_ids=[10]),
            dict(offset_seconds=2, chars=0, token_ids=[11, 12]),
            dict(offset_seconds=3, chars=0, token_ids=[13]),
            dict(offset_seconds=4, chars=1, token_ids=[14])],
            generated_token_ids=[10, 11, 12, 13, 14])
        result = gap_summary(row)
        self.assertEqual(result['max_content_event_gap_seconds'], 3)
        self.assertEqual(result['max_token_event_gap_seconds'], 1)
        self.assertEqual(result['longest_content_gaps'][0]['empty_text_tokens_inside'], 3)

    def test_real_token_gap_is_not_mislabeled_empty_text(self):
        row = dict(all_choice_timeline=[
            dict(offset_seconds=1, chars=1, token_ids=[10]),
            dict(offset_seconds=11, chars=1, token_ids=[11])], generated_token_ids=[10, 11])
        result = gap_summary(row)
        self.assertEqual(result['max_token_event_gap_seconds'], 10)
        self.assertEqual(result['empty_text_tokens'], 0)

    def test_stream_records_empty_choice_ids_and_checks_usage(self):
        class Response:
            def __enter__(self):
                return iter([
                    b'data: {"choices":[{"text":"ok","token_ids":[10]}]}\n',
                    b'data: {"choices":[{"text":"","token_ids":[11]}]}\n',
                    b'data: {"choices":[],"usage":{"prompt_tokens":1,"completion_tokens":2,"total_tokens":3}}\n',
                    b'data: [DONE]\n'])
            def __exit__(self, *args):
                return False
        with patch.object(HTTP.urllib.request, 'urlopen', return_value=Response()) as request:
            result = HTTP.stream_one('http://127.0.0.1:18320', 'test', 2,
                                     diagnostic=True, token_events=True)
        self.assertEqual(result['generated_token_ids'], [10, 11])
        self.assertEqual(len(result['all_choice_timeline']), 2)
        self.assertEqual(result['content_chunks'], 1)
        self.assertTrue(json.loads(request.call_args.args[0].data)['return_token_ids'])

    def test_templated_ids_and_natural_eos_allow_shorter_completion(self):
        class Response:
            def __enter__(self):
                return iter([
                    b'data: {"choices":[{"text":"ok","token_ids":[10]}]}\n',
                    b'data: {"choices":[{"text":"","token_ids":[1],"finish_reason":"stop"}]}\n',
                    b'data: {"choices":[],"usage":{"prompt_tokens":3,"completion_tokens":2,"total_tokens":5}}\n',
                    b'data: [DONE]\n'])
            def __exit__(self, *args):
                return False
        with patch.object(HTTP.urllib.request, 'urlopen', return_value=Response()) as request:
            result = HTTP.stream_one('http://127.0.0.1:18320', [0, 7, 8], 512,
                diagnostic=True, token_events=True, respect_eos=True)
        body = json.loads(request.call_args.args[0].data)
        self.assertEqual(body['prompt'], [0, 7, 8])
        self.assertFalse(body['ignore_eos'])
        self.assertEqual(result['completion_tokens'], 2)
        self.assertEqual(result['finish_reason'], 'stop')


if __name__ == '__main__':
    unittest.main()
