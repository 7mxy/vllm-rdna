"""CPU-only isolated ROCm10.1 gfx1030 build, never installs into vLLM."""
import hashlib
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
SDK = Path('/opt/deepseek-v41/venv/lib/python3.12/site-packages/_rocm_sdk_devel')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--attempt', default='0')
    parser.add_argument('--numerical-iteration', type=int, choices=(0, 1), default=0)
    parser.add_argument('--cpu-gate', default='SPLITK-CPU-GATE.json')
    args = parser.parse_args()
    if not args.attempt.isalnum() or len(args.attempt) > 3:
        raise ValueError('Short unique build attempt required')
    cpu = json.loads((HERE / args.cpu_gate).read_text())
    if cpu['passed'] is not True:
        raise RuntimeError('CPU gate required before compiling')
    for name, digest in cpu['reviewed_source_sha256'].items():
        if hashlib.sha256((HERE / name).read_bytes()).hexdigest() != digest:
            raise RuntimeError('CPU-gated source drift: ' + name)
    build = HERE / ('build/prototype' + args.attempt)
    build.mkdir(parents=True, exist_ok=False)
    temporary = HERE / 'build/compiler-tmp'
    temporary.mkdir(exist_ok=True)
    os.environ.update(ROCM_HOME=str(SDK), ROCM_PATH=str(SDK), HIP_PATH=str(SDK),
        HIP_ROOT_DIR=str(SDK), PYTORCH_ROCM_ARCH='gfx1030', MAX_JOBS='2',
        TORCH_EXTENSIONS_DIR=str(HERE / 'build'), TMPDIR=str(temporary),
        HIP_VISIBLE_DEVICES='', ROCR_VISIBLE_DEVICES='', CUDA_VISIBLE_DEVICES='')
    os.environ['PATH'] = str(SDK / 'bin') + ':' + str(Path(sys.executable).parent) + ':' + os.environ['PATH']
    import torch
    from torch.utils.cpp_extension import load, COMMON_HIP_FLAGS, COMMON_HIPCC_FLAGS
    source = HERE / 'runtime/csrc/rocm/mxfp4_dot2_moe.cu'
    flags = ['-O3', '-std=c++17', '-DDSV4_SPLITK_STANDALONE=1', '-save-temps']
    report = dict(prototype=1, build_attempt=args.attempt, cpu_gate=args.cpu_gate,
        focused_numerical_corrections_used=args.numerical_iteration,
        torch=torch.__version__, torch_hip=torch.version.hip, sdk=str(SDK),
        compiler=subprocess.check_output([str(SDK / 'bin/hipcc'), '--version'], text=True),
        source=str(source), source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        flags=flags, common_flags=COMMON_HIP_FLAGS + COMMON_HIPCC_FLAGS,
        scope='CPU compilation with all GPU visibility disabled; no model load or installation')
    with (HERE / ('SPLITK-BUILD-INTENT-' + args.attempt + '.json')).open('x') as stream:
        json.dump(report, stream, indent=2)
    library = load(name='dsv4_splitk_prototype' + args.attempt, sources=[str(source)],
        extra_cuda_cflags=flags, extra_cflags=['-O3', '-std=c++17'],
        extra_include_paths=[str(source.parent)], build_directory=str(build),
        with_cuda=True, is_python_module=False, verbose=True)
    report.update(library=str(library), library_sha256=hashlib.sha256(Path(library).read_bytes()).hexdigest())
    with (HERE / 'SPLITK-BUILD.json').open('x') as stream:
        json.dump(report, stream, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
