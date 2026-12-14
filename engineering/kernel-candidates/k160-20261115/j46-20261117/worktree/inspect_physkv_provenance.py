"""Read preserved seals and accepted histories, without importing the GPU runtime."""
import json
from pathlib import Path

import torch

ROOT = Path('/opt/deepseek-v41/archive/codex-bench/artifacts/dsv4-recovery-20261027/fast-correct-dspark-20261104')
HERE = Path(__file__).parent
NAMES = ['kernel-kernelphyskv1-E', 'kernel-kernelphyskv1-G', 'kernel-draftgraph2']


def main():
    torch.set_num_threads(2)
    identities = {n: json.loads((ROOT/n/'runtime-identity.json').read_text()) for n in NAMES}
    queues = [json.loads((ROOT/('queue-boundary43-cold-'+r+'.json')).read_text()) for r in ('kernelphyskv1','kerneldraftgraph2')]
    seals = {e['id']: e['files'] for queue in queues for e in queue['experiments']}
    report = dict(provenance={}, representative_packets={})
    for left, right in zip(NAMES, NAMES[1:]):
        files = seals[left].keys() | seals[right].keys()
        report['provenance'][left+'__'+right] = dict(
            source_seal_differences=[p for p in sorted(files) if seals[left].get(p) != seals[right].get(p)],
            extension_hashes_equal=identities[left]['extensions'] == identities[right]['extensions'],
            flag_differences={k: [identities[left]['flags'].get(k),identities[right]['flags'].get(k)]
                for k in identities[left]['flags'].keys() | identities[right]['flags'].keys()
                if identities[left]['flags'].get(k) != identities[right]['flags'].get(k)})
    for name in NAMES:
        outputs = json.loads((ROOT/name/'physical-pilot-outputs.json').read_text())['outputs']
        records = []
        for path in (ROOT/name/'traces').glob('verification-*.jsonl'):
            for line in path.read_text().splitlines():
                event = json.loads(line)
                if event['event'] == 'target_verification':
                    records.extend(event['records'])
        packets = []
        for phase, ordinal in (('Arithmetic',0),('Concurrent',0),('Primes',2),('Repeat',0),('Concurrent',1)):
            path = ROOT/name/'physical'/f'native-r0-L42-{phase}-{ordinal}.pt'
            p = torch.load(path, map_location='cpu', weights_only=True)
            matches = [r for r in records if r['input_positions'] == p['positions'].tolist()
                       and r['input_token_ids'] == p['input_ids'].tolist()]
            packets.append(dict(packet=path.name, positions=p['positions'].tolist(),
                input_ids=p['input_ids'].tolist(), request_ids=p['request_ids'],
                swa_slots=p['swa']['slots'].tolist(),
                matching_verification_records=matches,
                phase_output=[o for o in outputs if o['phase'] == phase]))
        report['representative_packets'][name] = packets
    target = HERE/'local-evidence'/'physical-kv-provenance-v1.json'
    with target.open('x') as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report['provenance'], indent=2))
    for name, packets in report['representative_packets'].items():
        print(name)
        for p in packets:
            print(p['packet'], 'positions', p['positions'], 'trace_matches', len(p['matching_verification_records']),
                  'accepted', [r['accepted_output_ids'] for r in p['matching_verification_records']])


if __name__ == '__main__':
    main()
