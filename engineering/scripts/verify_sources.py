"""Verify the published source snapshot without importing HIP or vLLM."""
import argparse
import hashlib
import json
from pathlib import Path

root = Path(__file__).resolve().parents[2]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('manifests', nargs='*', type=Path)
args = parser.parse_args()
manifests = args.manifests or sorted((root / 'engineering/provenance').glob('*source-manifest.json'))
count = 0
failures = []
for manifest in manifests:
    for entry in json.loads(manifest.read_text()):
        path = root / entry['path']
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != entry['published_sha256']:
            failures.append(entry['path'])
        count += 1
if failures:
    raise SystemExit('Source mismatch: ' + ', '.join(failures))
print(f'PASS: {count} published source hashes verified; no GPU initialization')
