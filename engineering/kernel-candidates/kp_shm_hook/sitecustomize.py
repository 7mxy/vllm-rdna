"""Kernel-perf chain with the shared-memory ordered reduce: production J19 chain + tiled split-K + fused quantize +
kp_shm_reduce (+ profiler). Each addition is default OFF behind its own flag. Do NOT set DSV4_KP_PACK_REDUCE together
with DSV4_KP_SHM_REDUCE (the shm reduce covers the BF16 rows the packed reduce handled)."""
import runpy

runpy.run_path('/opt/deepseek-v41/splitk/stagej19_fix3sel_hook/sitecustomize.py')

import kp_tiled_splitk

kp_tiled_splitk.install_import_hook()

import kp_fused_qdq

kp_fused_qdq.install_import_hook()

import kp_shm_reduce

kp_shm_reduce.install_import_hook()

import kp_profile

kp_profile.install_import_hook()
