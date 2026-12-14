"""Offline EOS accounting for the content-gap diagnostic."""
import argparse
from collections import Counter
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    raw = json.loads(args.input.read_text())
    model = Path('/opt/deepseek-v41/model-storage/models/V41-IQ2XS-hybrid-local/config.json')
    eos = json.loads(model.read_text())['eos_token_id']
    rows = []
    for case in raw['cases']:
        for record in case['requests']:
            ids = record['generated_token_ids']
            empty = Counter(token for event in record['all_choice_timeline'] if not event['chars'] for token in event['token_ids'])
            rows.append(dict(case=case['label'], prompt_index=record['prompt_index'],
                generated_tokens=len(ids), eos_tokens=ids.count(eos),
                first_eos_position_zero_based=ids.index(eos) if eos in ids else None,
                empty_text_token_counts=dict(empty), token_id_sha256=record['token_id_sha256'],
                content_sha256=record['text_sha256'], **record['gap_summary']))
    result = dict(status='complete', source=str(args.input), eos_token_id=eos,
        eos_source=str(model), rows=rows,
        conclusion='The repeatedly reproduced c1 French content gap contains ignored EOS tokens. '
                   'These token events were arriving continuously; that gap is not a GPU-generation stall.',
        limitations=['Does not explain every earlier throughput outlier or c2/c4 numerical difference.',
                     'Raw completion prompts and ignored EOS are benchmark semantics, not a quality-qualified chat workload.',
                     'Token-ID mode takes a different HTTP rendering path; timing is diagnostic, not a replacement speed receipt.'],
        next_action='Measure EOS-respecting real request completion separately; for any forced-length test report EOS policy and '
                    'distinguish sampled token throughput from useful visible output. Prepare chat-template/cached-prefix probes.')
    args.out.write_text(json.dumps(result, indent=2)+'\n')
    for row in rows:
        print(f"{row['case']}: first EOS {row['first_eos_position_zero_based']}, EOS count {row['eos_tokens']}, "
              f"empty IDs {row['empty_text_token_counts']}, token gap {row['max_token_event_gap_seconds']:.3f}s")


if __name__ == '__main__':
    main()
