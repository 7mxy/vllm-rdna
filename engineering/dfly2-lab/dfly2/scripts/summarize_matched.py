"""Reconcile isolated verifier counters, sampler audit and client token limits."""

import argparse
import json
from pathlib import Path

from safetensors import safe_open


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('window', type=Path)
    parser.add_argument('audit', type=Path)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    result = json.loads((args.window / 'correctness.json').read_text())['matched']
    response = json.loads((args.window / 'matched-response.json').read_text())
    request = json.loads((args.window / 'matched-request.json').read_text())
    audit = json.loads(args.audit.read_text())
    request_id = response['id'] + '-0'
    counts = audit['requests'][request_id]
    with safe_open(result['sample'], framework='numpy') as handle:
        ids = handle.get_tensor('input_ids').tolist()
        prompt_len = int(handle.get_tensor('prompt_len').reshape(-1)[0])
    target = response['choices'][0]['token_ids']
    old = ids[prompt_len:]
    first_difference = next((i for i, (x, y) in enumerate(zip(old, target)) if x != y), None)
    counters = result['counters']
    drafts = counters['vllm:spec_decode_num_drafts_total']
    accepted = counters['vllm:spec_decode_num_accepted_tokens_total']
    emitted = response['usage']['completion_tokens']
    assert counts['speculative_iterations'] == drafts
    assert counts['accepted_tokens'] == accepted
    assert counts['sampled_tokens'] == counts['prefill_tokens'] + drafts + accepted
    assert counters['vllm:generation_tokens_total'] == emitted == len(target)
    report = dict(request_id=request_id, prompt_identical=ids[:prompt_len] == request['prompt'],
        first_old_vs_live_difference=first_difference,
        old_and_live_tokens_at_difference=([old[first_difference], target[first_difference]]
            if first_difference is not None else None),
        speculative_request_iterations=drafts, proposed_draft_tokens=counters['vllm:spec_decode_num_draft_tokens_total'],
        verifier_accepted_draft_tokens=accepted, accepted_by_position=result['accepted_by_position'],
        prefill_emitted=counts['prefill_tokens'], sampler_tokens=counts['sampled_tokens'],
        client_emitted=emitted, output_limit_trim=counts['sampled_tokens'] - emitted,
        mean_verifier_accepted_per_spec_iteration=accepted/drafts,
        mean_client_emitted_per_spec_iteration_excluding_prefill=(emitted-counts['prefill_tokens'])/drafts,
        whole_request_tokens_per_second=emitted/result['seconds'],
        last_sampler_records=counts['last'],
        limitations=['Verifier statistics are recorded before output-limit truncation. '
                     'This request includes bounded tensor tracing; its wall time is '
                     'not a clean latency/performance measurement.'])
    args.out.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
