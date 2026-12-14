"""CPU memory budget and isolated HOT51/128K candidate; no server execution."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess

from prepare_prefix_candidate import BASE, SEALED

MANIFEST = Path('/opt/deepseek-v41/model-storage/models/V41-IQ2XS-hybrid-local/kp_iq_manifest.json')


def slot_bytes(weights):
    layers = {}
    for name, record in weights.items():
        layer, matrix = name.split('.')
        if matrix not in ('w1', 'w2', 'w3'):
            raise ValueError(f'Unknown weight: {name}')
        if record['n_bytes'] % record['n_experts']:
            raise ValueError(f'Non-integral expert payload: {name}')
        layers.setdefault(int(layer), {})[matrix] = record['n_bytes']//record['n_experts']
    if not layers or any(set(parts) != {'w1', 'w2', 'w3'} for parts in layers.values()):
        raise ValueError('Expected complete three-matrix payloads per MoE layer')
    return sum(sum(parts.values()) for parts in layers.values()), layers


def render(source):
    if source.count('MAXLEN=450560') != 1 or source.count('IQ_LRU=21 IQ_HOT=50') != 1:
        raise ValueError('Control memory-profile anchors changed; reconcile before staging')
    candidate = source.replace('MAXLEN=450560', 'MAXLEN=131072').replace(
        'IQ_LRU=21 IQ_HOT=50', 'IQ_LRU=22 IQ_HOT=51')
    guard = '''# STAGED P2 profile: 128Ki-token per-request cap, HOT51/LFU22.
# Historical comments below describe the original control, not this candidate.
if [[ ${DSV41_CANDIDATE_WINDOW:-} != P2-* ]]; then
  echo 'Refusing: requires an explicitly authorized guarded P2 window.' >&2
  exit 78
fi
for name in DECBAL FAST FAST_EXPERTS_INT8 FAST_DENSE_Q8 DSPARK_FT DRAFT_EP_REDUCE ENGRAM_NVME; do
  if [[ -n ${!name:-} ]]; then
    echo "Refusing unrelated inherited candidate setting: $name" >&2
    exit 78
  fi
done
'''
    lines = candidate.splitlines(keepends=True)
    lines.insert(1, guard)
    return ''.join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if BASE.read_bytes() != SEALED.read_bytes():
        raise RuntimeError('Production launcher changed since control seal')
    weights = json.loads(MANIFEST.read_text())
    per_slot, layers = slot_bytes(weights)
    source = BASE.read_text()
    candidate = render(source)
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out/'logs').mkdir()
    (args.out/'base-launcher.sh').write_text(source)
    target = args.out/'serve_context128_hot51.sh'
    target.write_text(candidate)
    syntax = subprocess.run(['bash', '-n', str(target)], capture_output=True, text=True)
    if syntax.returncode:
        raise RuntimeError(syntax.stderr)
    gib = 1024**3
    profiles = []
    for extra in (0, 1, 2):
        # Rounded startup log is a screening model, not allocator reconstruction.
        kv_low = 1.175*gib-extra*per_slot
        kv_high = 1.185*gib-extra*per_slot
        profiles.append(dict(hot=50+extra, lfu_slots=21+extra, static_slots=29,
            added_payload_bytes_per_gpu=extra*per_slot,
            estimated_kv_gib_low=kv_low/gib, estimated_kv_gib_high=kv_high/gib,
            linear_pool_screen_tokens_low=max(0, int(610862*kv_low/(1.185*gib))),
            linear_pool_screen_tokens_high=max(0, int(610862*kv_high/(1.175*gib)))))
    budget = dict(status='CPU_screen_only', per_additional_slot_bytes_per_gpu=per_slot,
        per_additional_slot_gib_per_gpu=per_slot/gib, layer_count=len(layers),
        layer_matrix_payloads=layers, profiles=profiles,
        source_manifest=str(MANIFEST), source_sha256=hashlib.sha256(MANIFEST.read_bytes()).hexdigest(),
        observed_kv_gib_rounded=1.18, observed_token_pool=610862,
        source_log='/opt/deepseek-v41/kernels/kp_v41/arm0/out/serve.log:816-820',
        candidate=dict(max_model_len=131072, hot=51, lfu_slots=22, static_slots=29,
                       screening_workload='4 requests at65536 prompt tokens +512 output tokens each'),
        limitations=['Payload excludes allocator padding, metadata, copy workspace and changed graph peaks.',
                     'Token-pool scaling is a crude linear screen; multiple KV groups/SWA can invalidate it.',
                     'Actual startup profile, KV pool, advertised capacity and retrieval quality must be measured.',
                     'No claim of4x128K support, context-quality qualification or decode speedup.',
                     'Lowering max_model_len alone would not allocate more VRAM to experts; this coupled profile adds one LFU slot.'])
    (args.out/'memory-budget.json').write_text(json.dumps(budget, indent=2)+'\n')
    (args.out/'manifest.json').write_text(json.dumps(dict(phase='P2', run_id=args.out.name,
        created_utc=datetime.now(timezone.utc).isoformat(), status='staged_not_run',
        hypothesis='Trading some long-context KV budget for one additional cached expert per layer/rank improves short-context decode.',
        control_checkpoint='P0-control-seal-20261129T1051',
        base_sha256=hashlib.sha256(source.encode()).hexdigest(),
        candidate_sha256=hashlib.sha256(candidate.encode()).hexdigest(),
        changed_lever='Coupled context-memory profile: MAXLEN131072,HOT51,LFU22; static29 unchanged.',
        retained='Same model, k19 library, BF16/FP8 contracts, original drafter, prefix off and all other control settings.',
        production_changed=False, server_started=False), indent=2)+'\n')
    (args.out/'result.json').write_text(json.dumps(dict(status='staged_not_run',
        cpu_budget='computed_not_measured', shell_syntax='pass', gpu_test='not_run',
        numerical_gate='not_run', context_capacity_gate='not_run', performance_gate='not_run'), indent=2)+'\n')
    (args.out/'handoff.json').write_text(json.dumps(dict(phase='P2', active_run=None,
        objective_complete=False, next_action='Review CPU budget and baseline numerical gate; only launch in an explicitly authorized isolated GPU window. Validate actual KV capacity, correctness and matched c1/c2/c4 before any claim.'), indent=2)+'\n')
    (args.out/'rollback.md').write_text('''# P2 staged context-memory profile rollback

Production is unchanged. To abandon this profile, leave it unexecuted and retain
these artifacts. The original launcher and its SHA-256 are preserved here and in
the P0 control seal. Never copy this reduced-context profile into production or
silently remove long-context capacity.

If later tested in an authorized exclusive GPU window, stop only the owned
candidate unit/cgroup and restore the existing V4.1 candidate3 configuration using
the verified window restoration procedure. Verify request drain, four workers,
health200, smoke completion and original context/KV settings before another run.
Do not delete the V4.1 drop-in to force an unrelated V4 rollback. The guard variable
is not downtime or promotion permission. A CPU budget is not a passed GPU gate.
''')
    print(json.dumps(dict(candidate=str(target), extra_slot_mib=per_slot/1024**2,
        profiles=profiles, production_changed=False, gpu_test='not_run'), indent=2))


if __name__ == '__main__':
    main()
