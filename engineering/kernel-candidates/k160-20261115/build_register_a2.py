"""CPU-only alignment-hardening build; original A1 binary/source stay immutable."""
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
SDK = Path("/opt/deepseek-v41/venv/lib/python3.12/site-packages/_rocm_sdk_devel")
build = ROOT / "build-register-a2"
build.mkdir(exist_ok=False)
temp = ROOT / "compiler-temp"
temp.mkdir(exist_ok=True)
os.environ.update(
    ROCM_HOME=str(SDK), ROCM_PATH=str(SDK), HIP_PATH=str(SDK), HIP_ROOT_DIR=str(SDK),
    PYTORCH_ROCM_ARCH="gfx1030", MAX_JOBS="2", TMPDIR=str(temp),
    HIP_VISIBLE_DEVICES="", ROCR_VISIBLE_DEVICES="", CUDA_VISIBLE_DEVICES="",
)
os.environ["PATH"] = str(SDK / "bin") + ":" + str(Path(sys.executable).parent) + ":" + os.environ["PATH"]
import torch
from torch.utils.cpp_extension import load

source = ROOT / "kp_mm_register_a2.cu"
library = load(
    name="kp_mm_register_a2", sources=[str(source)],
    extra_cuda_cflags=["-O3", "-std=c++17"], extra_cflags=["-O3", "-std=c++17"],
    build_directory=str(build), with_cuda=True, is_python_module=False, verbose=True,
)
report = dict(
    torch=torch.__version__, hip=torch.version.hip, library=str(library),
    source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
    library_sha256=hashlib.sha256(Path(library).read_bytes()).hexdigest(),
    change="Host pointer-alignment validation only; A1 device arithmetic retained.",
)
with (ROOT / "BUILD-register-a2.json").open("x") as stream:
    json.dump(report, stream, indent=2)
print(json.dumps(report), flush=True)
