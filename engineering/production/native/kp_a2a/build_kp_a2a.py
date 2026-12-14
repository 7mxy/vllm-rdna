"""CPU-only isolated gfx1030 build of kp_a2a (host-shm all-to-all). Usage: build_kp_a2a.py <attempt>. Builds to bughunt-ssd."""
import hashlib, json, os, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
SDK = Path('/opt/deepseek-v41/venv/lib/python3.12/site-packages/_rocm_sdk_devel')
attempt = sys.argv[1]; assert attempt.isalnum() and len(attempt) <= 3
build = Path('/opt/deepseek-v41/model-storage/kp_a2a_build/a' + attempt); build.mkdir(parents=True, exist_ok=False)
tmp = Path('/opt/deepseek-v41/model-storage/kp_a2a_build/compiler-tmp'); tmp.mkdir(parents=True, exist_ok=True)
os.environ.update(ROCM_HOME=str(SDK), ROCM_PATH=str(SDK), HIP_PATH=str(SDK), HIP_ROOT_DIR=str(SDK), PYTORCH_ROCM_ARCH='gfx1030',
                  MAX_JOBS='2', TORCH_EXTENSIONS_DIR='/opt/deepseek-v41/model-storage/kp_a2a_build', TMPDIR=str(tmp),
                  HIP_VISIBLE_DEVICES='', ROCR_VISIBLE_DEVICES='', CUDA_VISIBLE_DEVICES='')
os.environ['PATH'] = str(SDK / 'bin') + ':' + str(Path(sys.executable).parent) + ':' + os.environ['PATH']
import torch
from torch.utils.cpp_extension import load
source = HERE / 'kp_a2a.cu'
library = load(name='kp_a2a_a' + attempt, sources=[str(source)], extra_cuda_cflags=['-O3', '-std=c++17'],
               extra_cflags=['-O3', '-std=c++17'], build_directory=str(build), with_cuda=True, is_python_module=False, verbose=True)
report = dict(attempt=attempt, source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(), library=str(library),
              library_sha256=hashlib.sha256(Path(library).read_bytes()).hexdigest())
(HERE / ('BUILD-a%s.json' % attempt)).write_text(json.dumps(report, indent=2))
print('BUILT', library)
