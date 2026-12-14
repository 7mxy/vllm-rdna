"""CPU-only source/provenance preparation for the bounded research campaign."""
import hashlib
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CAMPAIGN = Path('/opt/deepseek-v41/archive/codex-bench/artifacts/dsv4-recovery-20261027')
SOURCE = Path('/opt/deepseek-v41/archive/dsv4-selector-fix-20261104')
FAST = CAMPAIGN / 'rocm101-foundation-v2'
sys.path.insert(0, str(CAMPAIGN))
from fingerprint import collect, sha


def main():
    files = collect(SOURCE)
    total = sum(Path(p).stat().st_size for p in files)
    comparison = {}
    for relative in (
        'vllm/models/deepseek_v4/amd/rdna/attention.py',
        'vllm/models/deepseek_v4/amd/rocm.py',
        'vllm/v1/worker/gpu/spec_decode/dspark.py',
        'csrc/libtorch_stable/sampler.cu',
    ):
        comparison[relative] = {
            label: sha(tree / relative) if (tree / relative).is_file() else None
            for label, tree in [('candidate', SOURCE), ('fast', FAST)]}
    report = dict(source=str(SOURCE), source_bytes=total,
                  source_files=len(files), free=shutil.disk_usage(ROOT).free,
                  comparison=comparison,
                  extension_files={p: h for p, h in files.items() if p.endswith('.so')})
    print(json.dumps(report, indent=2), flush=True)
    (ROOT / 'preparation.json').write_text(json.dumps(report, indent=2))
    target = ROOT / 'runtime'
    if target.exists():
        raise FileExistsError(target)
    if total > 4 * 1024**3 or shutil.disk_usage(ROOT).free - total < 10 * 1024**3:
        raise RuntimeError('Isolated source copy violates existing 10GiB floor')
    target.mkdir()
    for name, expected in files.items():
        origin = Path(name)
        dest = target / origin.relative_to(SOURCE)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(origin, dest)
        if sha(dest) != expected:
            raise RuntimeError('Source copy identity mismatch: ' + name)
    (ROOT / 'source-origin.json').write_text(json.dumps({
        'source': str(SOURCE), 'files': files,
        'closure_sha256': hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
    }, indent=2))


if __name__ == '__main__':
    main()
