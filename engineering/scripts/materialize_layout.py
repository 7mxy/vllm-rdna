"""Prepare a separate relocatable source layout; never launch, build or deploy."""
import argparse
import json
import shutil
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--output', type=Path, required=True)
parser.add_argument('--venv', type=Path, required=True)
parser.add_argument('--model', type=Path, required=True)
parser.add_argument('--engram', type=Path, required=True)
args = parser.parse_args()
root = Path(__file__).resolve().parents[2]
out = args.output.resolve()
out.mkdir(parents=True, exist_ok=False)
for src, dst in [('engineering/production/frozen', 'frozen'),
                 ('engineering/production/launchers', 'launchers'),
                 ('engineering/production/native', 'kernels'),
                 ('engineering/production/splitk', 'splitk')]:
    shutil.copytree(root / src, out / dst)
shutil.copytree(root / 'engineering/production/data/hist-iq1', out / 'kernels/kp_v41/arm0/hist-iq1')
(out / 'tuned-moe').mkdir()
changes = {
    '/opt/deepseek-v41/model-storage/models/V41-IQ2XS-hybrid-local': str(args.model.resolve()),
    '/opt/deepseek-v41/archive/dsv41-engram/DeepSeek-V4.1-Flash-Engram-IQ4_NL.gguf': str(args.engram.resolve()),
    '/opt/deepseek-v41/archive/dsv4-topk-tie-20261103/tuned-moe': str(out / 'tuned-moe'),
    '/opt/deepseek-v41/vllm-rdna': str(root),
    '/opt/deepseek-v41/venv': str(args.venv.resolve()),
    '/opt/deepseek-v41/host': str(Path.home()),
    '/opt/deepseek-v41/': str(out) + '/',
}
for path in out.rglob('*'):
    if path.is_file():
        try:
            text = path.read_text()
        except UnicodeDecodeError:
            continue
        for old, new in changes.items():
            text = text.replace(old, new)
        path.write_text(text)
(out / 'layout.json').write_text(json.dumps({'repository': str(root), 'substitutions': changes}, indent=2) + '\n')
print(f'Prepared {out}. No service or GPU was touched. See the g2 source and rebuild-hash limitations before launching.')
