"""CPU-only gfx1030 build of kp_gred (ordered host-memory all-reduce). Usage: build_kp_gred.py <attempt>"""
import hashlib, json, os, subprocess, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
SDK = Path(os.environ.get('ROCM_SDK_DEVEL', str(Path(sys.prefix) / 'lib/python3.12/site-packages/_rocm_sdk_devel')))
attempt = sys.argv[1]
assert attempt.isalnum() and len(attempt) <= 3
build = HERE / ('build/g' + attempt)
build.mkdir(parents=True, exist_ok=False)
tmp = HERE / 'build/compiler-tmp'
tmp.mkdir(exist_ok=True)
os.environ.update(ROCM_HOME=str(SDK), ROCM_PATH=str(SDK), HIP_PATH=str(SDK), HIP_ROOT_DIR=str(SDK), PYTORCH_ROCM_ARCH='gfx1030',
                  MAX_JOBS='2', TORCH_EXTENSIONS_DIR=str(HERE / 'build'), TMPDIR=str(tmp), HIP_VISIBLE_DEVICES='',
                  ROCR_VISIBLE_DEVICES='', CUDA_VISIBLE_DEVICES='')
os.environ['PATH'] = str(SDK / 'bin') + ':' + str(Path(sys.executable).parent) + ':' + os.environ['PATH']
import torch
from torch.utils.cpp_extension import load, COMMON_HIP_FLAGS, COMMON_HIPCC_FLAGS
source = HERE / (sys.argv[2] if len(sys.argv) > 2 else 'kp_gred.cu')
flags = ['-O3', '-std=c++17']
if sys.argv[3:] == ['direct-gather']:
    flags.append('-DKP_DIRECT_GATHER_BUILD')
library = load(name='kp_gred_g' + attempt, sources=[str(source)], extra_cuda_cflags=flags, extra_cflags=['-O3', '-std=c++17'],
               build_directory=str(build), with_cuda=True, is_python_module=False, verbose=True)
report = dict(attempt=attempt, torch=torch.__version__, torch_hip=torch.version.hip, source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
              flags=flags, common_flags=COMMON_HIP_FLAGS + COMMON_HIPCC_FLAGS, library=str(library),
              library_sha256=hashlib.sha256(Path(library).read_bytes()).hexdigest())
(HERE / ('BUILD-g%s.json' % attempt)).write_text(json.dumps(report, indent=2))
print(json.dumps(report, indent=2))
