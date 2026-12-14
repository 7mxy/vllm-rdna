"""CPU-only isolated gfx1030 build of the kp sparse-MLA decode kernel using the
vLLM production HIP flag set (torch COMMON flags + the vLLM appends that the
in-tree _rocm_C build applies), so the emitted device code can be matched
byte-for-byte against the shipped `_rocm_C` kernel. Usage: build_kp_attn_prod.py <attempt>"""
import hashlib, json, os, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
SDK = Path('/opt/deepseek-v41/venv/lib/python3.12/site-packages/_rocm_sdk_devel')
attempt = sys.argv[1]
assert attempt.isalnum() and len(attempt) <= 3
build = HERE / ('build/ka' + attempt)
build.mkdir(parents=True, exist_ok=False)
tmp = HERE / 'build/compiler-tmp'
tmp.mkdir(exist_ok=True)
os.environ.update(ROCM_HOME=str(SDK), ROCM_PATH=str(SDK), HIP_PATH=str(SDK), HIP_ROOT_DIR=str(SDK),
                  PYTORCH_ROCM_ARCH='gfx1030', MAX_JOBS='2', TORCH_EXTENSIONS_DIR=str(HERE / 'build'),
                  TMPDIR=str(tmp), HIP_VISIBLE_DEVICES='', ROCR_VISIBLE_DEVICES='', CUDA_VISIBLE_DEVICES='')
os.environ['PATH'] = str(SDK / 'bin') + ':' + str(Path(sys.executable).parent) + ':' + os.environ['PATH']
import torch
from torch.utils.cpp_extension import load, COMMON_HIP_FLAGS, COMMON_HIPCC_FLAGS
source = HERE / (sys.argv[2] if len(sys.argv) > 2 else 'kp_attn_decode.cu')
# Mirror cmake/utils.cmake get_torch_gpu_compiler_flags(HIP) + VLLM_ROCM_EXT_FLAGS.
vllm_appends = ['-DUSE_ROCM', '-DENABLE_FP8', '-U__HIP_NO_HALF_CONVERSIONS__',
                '-U__HIP_NO_HALF_OPERATORS__', '-Werror=unused-variable',
                '-fno-gpu-rdc', '--offload-compress']
flags = ['-O3', '-std=c++17'] + vllm_appends
library = load(name='kp_attn_ka' + attempt, sources=[str(source)],
               extra_cuda_cflags=flags, extra_cflags=['-O3', '-std=c++17'],
               build_directory=str(build), with_cuda=True, is_python_module=False, verbose=True)
report = dict(attempt=attempt, torch=torch.__version__, torch_hip=torch.version.hip,
              source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
              flags=flags, common_flags=COMMON_HIP_FLAGS + COMMON_HIPCC_FLAGS,
              library=str(library), library_sha256=hashlib.sha256(Path(library).read_bytes()).hexdigest())
(HERE / ('BUILD-ka%s.json' % attempt)).write_text(json.dumps(report, indent=2))
print(json.dumps(report, indent=2))
