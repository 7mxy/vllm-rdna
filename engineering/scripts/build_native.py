"""Compile recovered native sources in a separate materialized layout, with GPUs hidden.

Fresh builds require new qualification. This command does not start inference.
The historical g2 transport source must be supplied and hash-verified separately.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--layout', required=True, type=Path)
parser.add_argument('--kernel', required=True, choices=['iq', 'gemv', 'mhc', 'idx', 'route', 'direct-gather', 'fused-reduce', 'transport', 'splitk'])
parser.add_argument('--transport-source', type=Path)
args = parser.parse_args()
layout = args.layout.resolve()
if not (layout / 'layout.json').is_file():
    parser.error('First create a separate layout with materialize_layout.py')
kernels = layout / 'kernels'
records = {
    'iq': ('kp_iq_k32_h5g', 'kp_v41/iq2port/kern_h5g/kp_iq.cu', 'kp_v41/iq2port/kern_h5g/build/k32_h5g', []),
    'gemv': ('kp_gemv_g5', 'kp_v41/gemv/kp_gemv.cu', 'kp_v41/gemv/build/g5', []),
    'mhc': ('kp_mhc_m5', 'kp_v41/mhc/kp_mhc.cu.m5-backup', 'kp_v41/mhc/build/m5', []),
    'idx': ('kp_idx_x1', 'kp_v41/idxk/kp_idx.cu', 'kp_v41/idxk/build/x1', []),
    'route': ('kp_route_r4', 'kp_v41/route/kp_route_r4.cu', 'kp_v41/route/build/r4', []),
    'direct-gather': ('kp_gred_ga2', 'kp_gred/kp_gred.cu', 'kp_gred/build/ga2', ['-DKP_DIRECT_GATHER_BUILD']),
    'fused-reduce': ('kp_gred_gf3', 'kp_gred/kp_gred_fused.cu', 'kp_gred/build/gf3', []),
    'transport': ('kp_gred_g2', None, 'prod-j30/build/g2', []),
}
if args.kernel == 'splitk':
    name = 'dsv4_splitk_prototype0a'
    source = layout / 'splitk/runtime/csrc/rocm/mxfp4_dot2_moe.cu'
    build = layout / 'splitk/build/prototype0a'
    extra = ['-DDSV4_SPLITK_STANDALONE=1', '-save-temps']
else:
    name, rel, dest, extra = records[args.kernel]
    source = kernels / rel if rel else args.transport_source
    build = kernels / dest
if source is None or not source.is_file():
    parser.error('Exact historical transport source is missing. Supply --transport-source matching SHA256 f771b1d974a7624ef3ffe9a1defbd9d034777194e8419ddb627e1a1b8baef05e.')
source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
if args.kernel == 'transport' and source_hash != 'f771b1d974a7624ef3ffe9a1defbd9d034777194e8419ddb627e1a1b8baef05e':
    parser.error('Transport source does not match the historical build receipt')
build.mkdir(parents=True, exist_ok=False)
if args.kernel == 'mhc':
    # Extension loaders require a recognized source suffix. Preserve source bytes.
    copied = build / 'kp_mhc.cu'
    shutil.copyfile(source, copied)
    source = copied
sdk = Path(sys.prefix) / 'lib/python3.12/site-packages/_rocm_sdk_devel'
for key in ['HIP_VISIBLE_DEVICES', 'ROCR_VISIBLE_DEVICES', 'CUDA_VISIBLE_DEVICES']:
    os.environ[key] = ''
for key in ['ROCM_HOME', 'ROCM_PATH', 'HIP_PATH', 'HIP_ROOT_DIR']:
    os.environ[key] = str(sdk)
os.environ['PYTORCH_ROCM_ARCH'] = 'gfx1030'
os.environ['MAX_JOBS'] = '4'
os.environ['PATH'] = str(sdk / 'bin') + ':' + os.environ['PATH']
from torch.utils.cpp_extension import load
flags = ['-O3', '-std=c++17'] + extra
library = load(name=name, sources=[str(source)], extra_cuda_cflags=flags,
               extra_cflags=['-O3', '-std=c++17'], extra_include_paths=[str(source.parent)],
               build_directory=str(build), with_cuda=True, is_python_module=False)
if args.kernel == 'transport':
    shutil.copyfile(library, kernels / 'prod-j30/kp_gred_g2.so')
report = {'kernel': args.kernel, 'source_sha256': source_hash, 'flags': flags,
          'library': str(library), 'rebuilt_sha256': hashlib.sha256(Path(library).read_bytes()).hexdigest(),
          'gpu_qualified': False}
(build / 'publication-build.json').write_text(json.dumps(report, indent=2) + '\n')
print(json.dumps(report, indent=2))
