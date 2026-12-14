"""Summarize native frozen-call replay without importing GPU runtime."""
import json
from inspect_physkv_provenance import ROOT,HERE


def main():
    directory=ROOT/'kernel-kerneltargetstage3-T'/'native-probes'
    rows=[]
    for path in sorted(directory.glob('*.json')):
        p=json.loads(path.read_text())
        rows.append(dict(file=path.name,phase=p['context']['phase'],batch=p['context']['batch_sequence'],
            output_shape=p['argument_shapes'][2],
            distinct_outputs=len({p['baseline_sha256']}|{r['sha256'] for r in p['repeats']}),
            max_fp32_abs=max(r['max_abs'] for r in p['repeats']),
            max_bf16_differing=max(r['bf16_differing'] for r in p['repeats']),
            unchanged=p['model_output_unchanged']))
    with (HERE/'local-evidence'/'native-frozen-probe-analysis-v1.json').open('x') as f:
        json.dump(rows,f,indent=2)
    print(json.dumps(rows,indent=2))


if __name__=='__main__':
    main()
