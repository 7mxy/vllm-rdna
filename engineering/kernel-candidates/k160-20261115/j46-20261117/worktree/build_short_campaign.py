"""Prepare a sealed, finite A/B/C campaign using the proven restoration wrapper."""
import datetime
import hashlib
import json
from pathlib import Path
import shutil
import sys

HERE = Path(__file__).resolve().parent
ROOT = Path('/opt/deepseek-v41/archive/codex-bench/artifacts/dsv4-recovery-20261027')
HANDOFF = ROOT / 'fast-correct-dspark-20261104'
PYTHON = '/opt/deepseek-v41/venv/bin/python'
RUNTIME = HERE / 'runtime'
REV = 'short1'
sys.path.insert(0, str(ROOT))
from fingerprint import sha, collect


def main():
    HANDOFF.mkdir(exist_ok=False)
    template = json.loads((ROOT / 'final-qual-c2-handoff/queue-boundary43-cold-finalqual1.json').read_text())['experiments'][0]
    boot_template = json.loads((ROOT / 'final-qual-20261104/final-qual-cand-boot.json').read_text())
    experiments = []
    # A preserves the exact fastest repeated original V2 build. B/C share the
    # selector-corrected integration runtime and arithmetic, KV and graph settings.
    for label, width, corrected in [('A', 0, False), ('B', 0, True), ('C', 5, True)]:
        tree = RUNTIME if corrected else ROOT / 'rocm101-foundation-v2'
        env = dict(template['env'])
        env.update(CAMPAIGN_TREE=str(tree), PYTHONPATH=str(ROOT / '../dsv4-perf-20261023/hook') + ':' + str(tree),
                   VLLM_DSV4_WO_B_REDUCE_MODE='plain_fp32',
                   VLLM_DSV4_DETERMINISTIC_TOPK=str(int(corrected)),
                   VLLM_DSV4_CANONICAL_PREFILL_INDICES=str(int(corrected)),
                   VLLM_DSV4_CANONICAL_DECODE_INDICES=str(int(corrected)),
                   VLLM_DSV4_INDEXER_PREFILL_STABLE_TOPK='0',
                   VLLM_RDNA_PHASE_TIMING='0', DS_WIDTH=str(width),
                   FAST_ARM=label, FAST_BASE='http://127.0.0.1:18321')
        command = list(boot_template['server_command'])
        if width:
            command += ['--speculative-config', json.dumps(dict(method='dspark', num_speculative_tokens=width))]
        spec = dict(server_command=command, server_cwd=str(tree),
                    health_url=env['FAST_BASE'] + '/health', startup_seconds=800,
                    gates=[dict(id='provenance', required=True, timeout_seconds=90,
                        command=[PYTHON, '-B', str(HERE / 'gpu_provenance.py')]),
                        dict(id='short', required=True, timeout_seconds=600,
                        command=[PYTHON, '-B', str(HERE / 'short_benchmark.py')])])
        path = HANDOFF / ('boot-' + label + '.json')
        path.write_text(json.dumps(spec, indent=2))
        files = {str(p): sha(p) for p in [path, HERE / 'gpu_provenance.py', HERE / 'short_benchmark.py', ROOT / 'runner.py', ROOT / 'boot.py']}
        # Full source identity, not filename-only extension matching.
        files.update(collect(tree))
        experiments.append(dict(id='short-' + label,
            command=[PYTHON, '-B', str(ROOT / 'boot.py'), str(path)],
            cwd=str(ROOT), env=env, files=files, source_seals=[],
            timeout_seconds=1500, gpu=True, model_boot=True,
            required_gates=['provenance', 'short'],
            qualification_scope='short greedy accepted-output performance; long/PPL not implied'))
    queue = dict(budget_seconds=5100, max_boots=3, state_file='state-short1.json',
                 short_cache_root='/tmp/d4fast1104', experiments=experiments)
    (HANDOFF / ('queue-boundary43-cold-' + REV + '.json')).write_text(json.dumps(queue, indent=2))
    wrapper = (ROOT / 'final-qual-c2-handoff/wrapper.py').read_text()
    wrapper = wrapper.replace("    q = json.loads(QUEUE.read_text())", "    if Path('/run/systemd/shutdown/scheduled').exists():\n        raise RuntimeError('Pending shutdown: do not touch C2')\n    if time.time() > 1793811075:\n        raise RuntimeError('Insufficient remaining campaign time')\n    q = json.loads(QUEUE.read_text())")
    wrapper = wrapper.replace("'User 2026-10-30T13:05:01Z persistent autonomous instruction'", "'User 2026-11-04T14:36:15Z bounded FAST+CORRECT+DSPARK campaign'")
    wrapper = wrapper.replace('runner.wait(timeout=8000)', 'runner.wait(timeout=5200)')
    (HANDOFF / 'wrapper.py').write_text(wrapper)
    shutil.copy2(ROOT / 'final-qual-c2-handoff/restore_c2.sh', HANDOFF / 'restore_c2.sh')
    # Precreate a short symlink to the isolated home-volume caches, preserving
    # the unchanged 10GiB floor on both filesystems.
    cache = HERE / 'local-evidence/cache'
    cache.mkdir(parents=True, exist_ok=True)
    short = Path('/tmp/d4fast1104')
    if short.exists() or short.is_symlink():
        raise FileExistsError(short)
    short.symlink_to(cache)
    print(json.dumps(dict(handoff=str(HANDOFF), revision=REV, experiments=3,
                         timeout_seconds=5100, GPU_stop_utc='2026-11-04T18:16:15Z')))


if __name__ == '__main__':
    main()
