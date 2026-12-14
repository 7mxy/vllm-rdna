"""C2 production J24 hook chain (2026-11-11): sealed J19 chain + tiled split-K prefill + fused FP8 activation quantize +
shared-memory ordered TP reduce (replaces the packed BF16 reduce). Frozen copies of the kp modules live one directory up;
qualified as arm j16ku1 (wide fused quantize, library a5)."""
import runpy

runpy.run_path('/opt/deepseek-v41/splitk/stagej19_fix3sel_hook/sitecustomize.py')

import kp_tiled_splitk

kp_tiled_splitk.install_import_hook()

import kp_fused_qdq

kp_fused_qdq.install_import_hook()

import kp_shm_reduce

kp_shm_reduce.install_import_hook()
