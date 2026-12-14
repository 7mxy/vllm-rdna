"""Check saved drafter inputs against independent target/response receipts."""

import argparse
import json
from pathlib import Path

import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('replay', type=Path)
    parser.add_argument('window', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    response = json.loads((args.window/'matched-response.json').read_text())
    request = json.loads((args.window/'matched-request.json').read_text())
    prefix = len(request['prompt'])
    config = json.loads(Path('/opt/deepseek-v41/model-storage/models/V41-IQ2XS-hybrid-local/config.json').read_text())
    ratios = config.get('text_config', config)['compress_ratios']
    tokens = response['choices'][0]['token_ids']
    targets = [torch.load(path, weights_only=True, map_location='cpu')
               for path in sorted(args.replay.glob('target-*.pt'))]
    reports = []
    for path in sorted(args.replay.glob('draft-*.pt')):
        data = torch.load(path, weights_only=True, map_location='cpu')['inputs']
        source = int(data['query_start'][1] - data['rejected'][0] - 1)
        anchor = int(data['anchors'][0])
        checks = dict(anchor=int(data['positions'][source]) + 1 == anchor,
            bonus=int(data['bonus'][0]) == tokens[anchor-prefix],
            request_id=data['request_ids'] == [response['id']+'-0'],
            query_rows=int(data['query_start'][-1]) == len(data['positions']),
            causal_positions=int(data['positions'][source]) < anchor)
        picks_checked = 0
        for layer, chunks in data['snapshots'].items():
            ratio = ratios[int(layer)]
            for rows, positions, picks in chunks:
                assert int(positions.max()) < 512 * ratio
                columns = torch.arange(512).expand(len(positions), -1)
                expected = columns.masked_fill(columns >= (positions[:,None]+1)//ratio, -1)
                checks.setdefault('target_short_fill_indices', True)
                checks['target_short_fill_indices'] &= torch.equal(picks.long(), expected)
                picks_checked += len(positions)
        norm_checked = False
        for target in targets:
            metadata = target['metadata']
            if source == 0 and torch.equal(data['positions'], metadata['positions']):
                checks['target_request_rows'] = torch.equal(data['idx_mapping'], metadata['idx_mapping'])
                checks['target_query_rows'] = torch.equal(data['query_start'], metadata['query_start'])
                checks['target_sequence_lengths'] = torch.equal(data['seq_lens'], metadata['seq_lens'])
                checks['target_input_tokens'] = torch.equal(data['input_ids'], metadata['input_ids'])
                norm = target['operations']['model.norm'][0]['output']
                checks['authoritative_target_normalized_hidden'] = torch.equal(data['normalized_hidden'], norm)
                norm_checked = True
        for latent, keys, correction_keys in data['layers']:
            context_len = latent.shape[1]
            expected_block = torch.arange(context_len, context_len+6).expand(1,6,-1)
            checks.setdefault('block_slots', True)
            checks['block_slots'] &= torch.equal(keys[:,:,-6:].long(), expected_block)
            checks.setdefault('correction_excludes_draft_block', True)
            checks['correction_excludes_draft_block'] &= bool((correction_keys[:,:,-6:] == -1).all())
        assert all(checks.values()), (path, checks)
        reports.append(dict(path=str(path), source_row=source, anchor=anchor,
            checks=checks, short_fill_rows_checked=picks_checked,
            independent_target_norm_comparison_available=norm_checked))
    result = dict(captures=reports, limitations=[
        'Raw selected KV cache bytes were not separately saved; compact float '
        'latents cannot yet be independently compared against those raw bytes.',
        'Norm authority is checked only where the selected source is row zero '
        'in one of the three saved target traces. Other rows are not certified.'])
    args.out.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
