"""Publish small source patches and structured evidence, never runtime binaries."""
import difflib
import hashlib
import json
from pathlib import Path
import re
import shutil

HERE = Path(__file__).parent
BASE = Path('/opt/deepseek-v41/archive/dsv4-selector-fix-20261104')
ROOT = Path('/opt/deepseek-v41/archive/codex-bench/artifacts/dsv4-recovery-20261027/fast-correct-dspark-20261104')
OUT = HERE / 'docs/deepseek-v4-fast-correct-dspark-20261104'
FILES = [
    'vllm/models/deepseek_v4/amd/rdna/attention.py',
    'vllm/v1/worker/gpu/input_batch.py',
    'vllm/v1/worker/gpu/sample/sampler.py',
    'vllm/v1/worker/gpu/spec_decode/rejection_sampler.py',
    'vllm/v1/worker/gpu/spec_decode/research_trace.py',
]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def safe_json(path, destination):
    assert path.stat().st_size < 8 * 1024**2, path
    content = path.read_text()
    # No live environments, process arguments, authorization headers or raw dumps.
    assert not re.search(r'(?i)(?:Bearer\s+[A-Za-z0-9_.-]{16,}|gh[pousr]_[A-Za-z0-9]{20,}|-----BEGIN .*PRIVATE KEY)', content)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(content)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    patch = []
    identities = {}
    for relative in FILES:
        old, new = BASE / relative, HERE / 'runtime' / relative
        a = old.read_text().splitlines(True) if old.exists() else []
        b = new.read_text().splitlines(True)
        patch.extend(difflib.unified_diff(a, b,
            fromfile='a/' + relative if old.exists() else '/dev/null', tofile='b/' + relative))
        identities[relative] = dict(base=sha(old) if old.exists() else None, integrated=sha(new))
    (OUT / 'runtime-integration.patch').write_text(''.join(patch))
    identities['extensions'] = {p.name: sha(p) for p in (HERE / 'runtime/vllm').glob('*.so')}
    (OUT / 'source-binary-identities.json').write_text(json.dumps(identities, indent=2))
    for path in (HERE / 'local-evidence').glob('*.json'):
        safe_json(path, OUT / 'evidence' / path.name)
    for arm in ['short-A', 'short-B', 'short-C', 'diag-B', 'diag-C', 'long-A', 'long-B', 'long-C']:
        source = ROOT / arm
        boot_name = ('boot-' + arm[-1] + '.json') if arm.startswith('short-') else (arm + '-boot.json')
        if (ROOT / boot_name).exists():
            safe_json(ROOT / boot_name, OUT / 'configs' / boot_name)
        for pattern in ('short-summary.json', 'diagnostic-outputs.json', 'native-decode-replay.json',
                        'runtime-identity.json', 'model-extension-provenance.json',
                        'qual-*.json', 'concurrency4.json', 'ppl.json', 'ppl-requests.json'):
            for path in source.glob(pattern):
                safe_json(path, OUT / 'evidence' / arm / path.name)
        if (source / 'result.json').exists():
            result = json.loads((source / 'result.json').read_text())
            compact = {k: v for k, v in result.items() if k in (
                'id', 'started', 'ended', 'exit_code', 'verdict', 'guard_reason',
                'kfd_clients_before', 'kfd_clients_after', 'production_qualified',
                'qualification_scope', 'timeout_seconds')}
            # Source closure is independently retained locally; publish hashes, not
            # giant pathname maps or serialized live environments.
            compact['source_closure_sha256'] = hashlib.sha256(json.dumps(result.get('files', {}), sort_keys=True).encode()).hexdigest()
            target = OUT / 'evidence' / arm / 'execution-result.json'
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(json.dumps(compact, indent=2))
    for revision in ('short1', 'diag1', 'long1'):
        path = ROOT / ('boundary43-c2-handoff-' + revision) / 'result.json'
        if path.exists():
            safe_json(path, OUT / 'evidence' / ('c2-handoff-' + revision + '.json'))
    for arm in ('B', 'C'):
        # Small decision traces, not logits/KV tensor captures. Full records keep
        # proposal IDs, greedy decisions and independent before/after positions.
        for path in (ROOT / ('diag-' + arm) / 'traces').glob('verification-*.jsonl'):
            safe_json(path, OUT / 'evidence' / ('diag-' + arm) / path.name)
    sizes = [(p.relative_to(OUT).as_posix(), p.stat().st_size) for p in OUT.rglob('*') if p.is_file()]
    assert sum(size for _, size in sizes) < 24 * 1024**2
    assert not any(name.endswith(('.so', '.safetensors', '.pt', '.bin')) for name, _ in sizes)
    (OUT / 'publication-manifest.json').write_text(json.dumps(dict(
        total_bytes=sum(size for _, size in sizes), files=sizes,
        exclusions=['runtime binaries', 'model weights', 'large tensor captures',
                    'live full environments', 'raw engine dumps', 'local source closure pathname map']), indent=2))
    print(json.dumps(dict(output=str(OUT), files=len(sizes), bytes=sum(size for _, size in sizes))))


if __name__ == '__main__':
    main()
