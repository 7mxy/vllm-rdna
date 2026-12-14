"""Print policy and exact visited-anchor results from the completed receipt."""
import json
from pathlib import Path


def main():
    result = json.loads(Path('p00-greedy-simulation.json').read_text())
    summary = {}
    for depth,modes in result['depths'].items():
        row = {name:dict(windows=modes[name]['evaluated_windows'],
                       mean_emitted=modes[name]['mean_emitted_length'],
                       accepted_draft_sum=modes[name]['accepted_draft_tokens'],
                       hypothetical_emitted_sum=modes[name]['hypothetical_emitted_tokens'])
               for name in ('original_offline_stride2','all_395_common_anchors','all_eligible_at_this_depth')}
        for name in ('simulated_live_ignore_eos','simulated_live_honor_eos'):
            row[name] = {key:modes[name][key] for key in ('iteration_count','accepted_draft_tokens',
                'verifier_accepted_prefix_total_available','emitted_tokens','target_tokens',
                'mean_emitted_per_decode_iteration','stop_reason','visited_anchors',
                'scored_proposal_tokens','capture_truncated_verification_iterations')}
        row['stride_bias_original_minus_common'] = modes['original_offline_stride2']['mean_emitted_length']-modes['all_395_common_anchors']['mean_emitted_length']
        row['progression_minus_common'] = modes['simulated_live_ignore_eos']['mean_emitted_per_decode_iteration']-modes['all_395_common_anchors']['mean_emitted_length']
        row['progression_minus_original'] = modes['simulated_live_ignore_eos']['mean_emitted_per_decode_iteration']-modes['original_offline_stride2']['mean_emitted_length']
        summary[depth] = row
    Path('simulation-summary.json').write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary,indent=2))


if __name__ == '__main__':
    main()
