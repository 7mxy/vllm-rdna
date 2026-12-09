"""CPU-only ROCm 10.1 routing build; uses the isolated v0.34 venv."""
import hashlib
import json
import os
from pathlib import Path
import sys

here = Path(__file__).resolve().parent
sdk = Path(sys.prefix) / 'lib/python3.12/site-packages/_rocm_sdk_devel'
tag = sys.argv[1]
build = here / 'build' / tag
build.mkdir(parents=True, exist_ok=False)
os.environ.update(ROCM_HOME=str(sdk), ROCM_PATH=str(sdk), HIP_PATH=str(sdk),
                  HIP_ROOT_DIR=str(sdk), PYTORCH_ROCM_ARCH='gfx1030', MAX_JOBS='4',
                  HIP_VISIBLE_DEVICES='', ROCR_VISIBLE_DEVICES='')
os.environ['PATH'] = str(sdk / 'bin') + ':' + str(Path(sys.executable).parent) + ':' + os.environ['PATH']
from torch.utils.cpp_extension import load

src = here / (sys.argv[2] if len(sys.argv) > 2 else 'kp_route.cu')
lib = load(name='kp_route_' + tag, sources=[str(src)],
           extra_cuda_cflags=['-O3', '-std=c++17'], extra_cflags=['-O3', '-std=c++17'],
           build_directory=str(build), with_cuda=True, is_python_module=False)
report = dict(library=str(lib), sha256=hashlib.sha256(Path(lib).read_bytes()).hexdigest(),
              src_sha256=hashlib.sha256(src.read_bytes()).hexdigest())
(build / 'build.json').write_text(json.dumps(report, indent=2))
print(json.dumps(report))
