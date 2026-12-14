"""Download external weights explicitly, never silently select a floating revision."""
import argparse
import json
from pathlib import Path

manifest = json.loads((Path(__file__).resolve().parents[1] / 'models/download-manifest.json').read_text())
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('component', choices=['target', 'dense_and_dspark', 'drafter'])
parser.add_argument('--repo')
parser.add_argument('--revision')
parser.add_argument('--output', required=True, type=Path)
args = parser.parse_args()
spec = manifest[args.component]
repo = args.repo or spec.get('repo')
revision = args.revision or spec.get('revision')
if not repo or not revision or len(revision) != 40 or any(c not in '0123456789abcdef' for c in revision.lower()):
    parser.error('Supply the verified repository and immutable 40-character revision; original target/dense revisions remain unresolved.')
from huggingface_hub import snapshot_download
snapshot_download(repo_id=repo, revision=revision, local_dir=str(args.output))
