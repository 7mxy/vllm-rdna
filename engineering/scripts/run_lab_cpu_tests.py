"""Run existing lab tests in a temporary source layout with no GPU visibility."""
import argparse
import importlib.util
import json
import os
import re
from pathlib import Path
import shutil
import subprocess
import sys

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--repository', type=Path, default=Path(__file__).resolve().parents[2])
parser.add_argument('--lab', type=Path)
parser.add_argument('--angel', type=Path)
parser.add_argument('--scratch', type=Path, required=True)
parser.add_argument('--suite', choices=['all', 'cpu', 'preflight'], default='all')
args = parser.parse_args()
repo = args.repository.resolve()
lab = args.lab or repo / 'engineering/dfly2-lab'
angel = args.angel or repo / 'engineering/AngelSpec'
scratch = args.scratch.resolve()
scratch.mkdir(parents=True, exist_ok=False)
for src, dst in [(lab, 'lab'), (angel, 'AngelSpec'),
                 (repo / 'engineering/production/frozen', 'frozen'),
                 (repo / 'engineering/production/launchers', 'launchers')]:
    shutil.copytree(src, scratch / dst)
for label in ['target', 'drafter']:
    dst = scratch / ('model-' + label)
    dst.mkdir()
    shutil.copyfile(repo / f'engineering/models/{label}-config.json', dst / 'config.json')
    shutil.copyfile(repo / f'engineering/models/{label}-model.safetensors.index.json', dst / 'model.safetensors.index.json')
(scratch / 'DS-V4.1-Flash-DFly2-B6').symlink_to(scratch / 'model-drafter', target_is_directory=True)
substitutions = {
    '/opt/deepseek-v41/model-storage/models/V41-IQ2XS-hybrid-local': str(scratch / 'model-target'),
    '/opt/deepseek-v41/dfly2-data/DS-V4.1-Flash-DFly2-B6': str(scratch / 'model-drafter'),
    '/opt/deepseek-v41/vllm-rdna': str(repo),
    '/opt/deepseek-v41/venv': sys.prefix,
    '/opt/deepseek-v41/frozen': str(scratch / 'frozen'),
    '/opt/deepseek-v41/launchers': str(scratch / 'launchers'),
    '/opt/deepseek-v41/lab': str(scratch / 'lab'),
    '/opt/deepseek-v41/AngelSpec': str(scratch / 'AngelSpec'),
    '/opt/deepseek-v41/': str(scratch) + '/',
}
for folder in ['lab', 'AngelSpec', 'frozen', 'launchers']:
    for path in (scratch / folder).rglob('*'):
        if path.is_file():
            text = path.read_text()
            for old, new in substitutions.items():
                text = text.replace(old, new)
            path.write_text(text)
            if folder == 'launchers':
                # Renderer tests check artifact existence, never load these
                # inert placeholders. They are not native-build qualification.
                for name in re.findall(r'/[A-Za-z0-9_./-]+\.(?:so|gguf)', text):
                    artifact = Path(name)
                    if artifact.is_relative_to(scratch):
                        artifact.parent.mkdir(parents=True, exist_ok=True)
                        artifact.touch()
spec = importlib.util.spec_from_file_location('publication_renderer_fixture', scratch / 'lab/dfly2/launch/phase2.py')
renderer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(renderer)
rendered_env, _ = renderer.stock_arguments()
for value in vars(renderer).values():
    if isinstance(value, Path) and value.suffix == '.so' and value.is_relative_to(scratch):
        value.parent.mkdir(parents=True, exist_ok=True)
        value.touch()
for key, value in rendered_env.items():
    if value.endswith(('.so', '.gguf')):
        artifact = Path(value)
        if not artifact.is_relative_to(scratch):
            raise RuntimeError('Renderer fixture attempted to leave the temporary layout')
        artifact.parent.mkdir(parents=True, exist_ok=True)
        artifact.touch()
env = dict(os.environ, HIP_VISIBLE_DEVICES='', ROCR_VISIBLE_DEVICES='',
           CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
           OPENBLAS_NUM_THREADS='1', PYTHONDONTWRITEBYTECODE='1',
           PYTHONPATH=str(scratch / 'lab/dfly2') + ':' + str(scratch / 'AngelSpec'),
           DFLY2_TEST_FORK=str(repo),
           DFLY2_TEST_RUNNER=str(repo / 'vllm/v1/worker/gpu/model_runner.py'))
results = []
for name, directory, pattern in [('cpu', scratch / 'lab/dfly2', 'test_*cpu.py'),
                                 ('preflight', scratch / 'lab/dfly2/launch', 'test_phase2_preflight.py')]:
    if args.suite not in {'all', name}:
        continue
    command = [sys.executable, '-B', '-m', 'unittest', 'discover', '-s', str(directory), '-p', pattern, '-v']
    run = subprocess.run(command, env=env, capture_output=True, text=True)
    (scratch / (name + '.log')).write_text(run.stdout + run.stderr)
    print(name, 'exit', run.returncode, '\n' + '\n'.join(run.stderr.splitlines()[-6:]), flush=True)
    results.append({'suite': name, 'exit_code': run.returncode})
(scratch / 'results.json').write_text(json.dumps(results, indent=2) + '\n')
raise SystemExit(0 if all(x['exit_code'] == 0 for x in results) else 1)
