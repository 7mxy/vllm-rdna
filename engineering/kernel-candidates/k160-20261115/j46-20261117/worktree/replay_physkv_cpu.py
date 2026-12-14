"""FP32 attention counterfactuals and accepted-history audit on existing captures.

This is an operand diagnostic, not target-model execution or GPU qualification.
"""
import hashlib
import json
import sys
from pathlib import Path

import torch

from physical_kv import unpack
from inspect_physkv_provenance import ROOT, HERE, NAMES


def reference(q_packet, kv_packet):
    outputs = []
    for i, q in enumerate(q_packet['q'].float()):
        keys = []
        for name in ('swa', 'compressed'):
            if name not in kv_packet:
                continue
            p = kv_packet[name]
            start, end = p['csr_indptr'][i:i+2].tolist()
            keys.append(unpack(p)[p['csr_to_packet'][start:end]])
        kv = torch.cat(keys)
        scores = q @ kv.T * q_packet['scale']
        if 'sink' in q_packet:
            scores = torch.cat((scores, q_packet['sink'].float().reshape(-1,1)), dim=1)
            kv = torch.cat((kv, torch.zeros_like(kv[:1])))
        outputs.append(scores.softmax(dim=-1) @ kv)
    return torch.stack(outputs)


def main():
    torch.set_num_threads(4)
    if '--summary' in sys.argv:
        saved = json.loads((HERE/'local-evidence'/'physical-kv-cpu-replay-v2.json').read_text())
        for name, audits in saved['history_audit'].items():
            print(name, [(a['packet'], [q['position'] for q in a['queries'] if not q['candidates']])
                  for a in audits if 'L42-' in a['packet'] and any(not q['candidates'] for q in a['queries'])])
        return
    report = dict(scope='CPU FP32 attention diagnostic, NOT target-only model qualification', history_audit={}, counterfactuals=[])
    for name in NAMES:
        outputs = json.loads((ROOT/name/'physical-pilot-outputs.json').read_text())['outputs']
        audits = []
        for path in sorted((ROOT/name/'physical').glob('native-r0-*.pt')):
            p = torch.load(path, map_location='cpu', weights_only=True)
            phase = next(o for o in outputs if o['phase'] == p['phase'])
            queries = []
            for i, position in enumerate(p['positions'].tolist()):
                group = int(p['token_to_request'][i])
                first = next(j for j in range(i+1) if int(p['token_to_request'][j]) == group)
                base = int(p['positions'][first])
                candidates = []
                for candidate_phase in outputs:
                    for request, (prompt, result) in enumerate(zip(candidate_phase['prompt_ids'], candidate_phase['results'])):
                        history = prompt + result['token_ids']
                        if len(history) < base:
                            continue
                        actual = history[:base] + p['input_ids'][first:i].tolist()
                        digest = hashlib.sha256(json.dumps(actual).encode()).hexdigest()
                        if digest == p['input_prefix_sha256'][i]:
                            candidates.append(dict(phase=candidate_phase['phase'], request=request,
                                current_is_accepted=position<len(history) and history[position]==int(p['input_ids'][i])))
                queries.append(dict(position=position, cycle_base=base, candidates=candidates))
            audits.append(dict(packet=path.name, queries=queries))
        report['history_audit'][name] = audits
    for left, right, phase, ordinal in ((NAMES[0],NAMES[1],'Arithmetic',0),
            (NAMES[0],NAMES[1],'Concurrent',0), (NAMES[1],NAMES[2],'Arithmetic',0),
            (NAMES[1],NAMES[2],'Concurrent',0), (NAMES[1],NAMES[2],'Primes',2),
            (NAMES[1],NAMES[2],'Repeat',0)):
        filename = f'native-r0-L42-{phase}-{ordinal}.pt'
        a,b = (torch.load(ROOT/n/'physical'/filename, map_location='cpu', weights_only=True) for n in (left,right))
        aa, ab, bb = reference(a,a), reference(a,b), reference(b,b)
        row = dict(left=left,right=right,packet=filename,
            cpu_vs_native_left_max_abs=float((aa-a['native_output'].float()).abs().max()),
            cpu_vs_native_right_max_abs=float((bb-b['native_output'].float()).abs().max()),
            kv_only_counterfactual_max_abs=float((aa-ab).abs().max()),
            combined_counterfactual_max_abs=float((aa-bb).abs().max()))
        report['counterfactuals'].append(row)
    target = HERE/'local-evidence'/'physical-kv-cpu-replay-v3.json'
    with target.open('x') as f:
        json.dump(report,f,indent=2)
    for name, audits in report['history_audit'].items():
        queries=[q for a in audits for q in a['queries']]
        print(name, 'queries',len(queries),'unique accepted-prefix matches',sum(len(q['candidates'])==1 for q in queries),
              'unmatched',sum(not q['candidates'] for q in queries))
        print('unmatched L42', [(a['packet'], [q['position'] for q in a['queries'] if not q['candidates']])
              for a in audits if 'L42-' in a['packet'] and any(not q['candidates'] for q in a['queries'])])
        print('L42 phase boundary identities', [(a['packet'], sorted({c['phase'] for q in a['queries'] for c in q['candidates']}))
              for a in audits if 'L42-' in a['packet'] and ('Arithmetic-0' in a['packet'] or 'Concurrent-0' in a['packet'] or 'Primes-0' in a['packet'])])
    print(json.dumps(report['counterfactuals'],indent=2))


if __name__ == '__main__':
    main()
