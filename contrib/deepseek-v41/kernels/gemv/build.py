"""CPU-only gfx1030 build of kp_gemv (no GPU needed). Usage: build.py <tag>"""
import hashlib, json, os, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
SDK = Path(os.environ.get('ROCM_SDK_DEVEL', str(Path(sys.prefix) / 'lib/python3.12/site-packages/_rocm_sdk_devel')))
tag = sys.argv[1]
build = HERE / ('build/' + tag); build.mkdir(parents=True, exist_ok=False)
tmp = HERE / 'build/tmp'; tmp.mkdir(exist_ok=True)
os.environ.update(ROCM_HOME=str(SDK), ROCM_PATH=str(SDK), HIP_PATH=str(SDK), HIP_ROOT_DIR=str(SDK), PYTORCH_ROCM_ARCH='gfx1030',
                  MAX_JOBS='4', TORCH_EXTENSIONS_DIR=str(HERE / 'build'), TMPDIR=str(tmp), HIP_VISIBLE_DEVICES='', ROCR_VISIBLE_DEVICES='')
os.environ['PATH'] = str(SDK / 'bin') + ':' + str(Path(sys.executable).parent) + ':' + os.environ['PATH']
import torch
from torch.utils.cpp_extension import load
src = HERE / 'kp_gemv.cu'
lib = load(name='kp_gemv_' + tag, sources=[str(src)], extra_cuda_cflags=['-O3', '-std=c++17'], extra_cflags=['-O3', '-std=c++17'],
           build_directory=str(build), with_cuda=True, is_python_module=False, verbose=False)
rep = dict(tag=tag, library=str(lib), sha256=hashlib.sha256(Path(lib).read_bytes()).hexdigest(), src_sha256=hashlib.sha256(src.read_bytes()).hexdigest())
(HERE / ('BUILD-%s.json' % tag)).write_text(json.dumps(rep, indent=2)); print(json.dumps(rep))
