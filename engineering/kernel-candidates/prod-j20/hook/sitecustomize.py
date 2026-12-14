"""C2 production J20 hook chain (2026-11-10): sealed J19 chain + tiled split-K prefill + packed BF16 reduce + fused FP8
activation quantize. Frozen copies of the kp modules live one directory up; qualified as arm j16kq8."""
import runpy

runpy.run_path('/opt/deepseek-v41/splitk/stagej19_fix3sel_hook/sitecustomize.py')

import kp_tiled_splitk

kp_tiled_splitk.install_import_hook()

import kp_pack_reduce

kp_pack_reduce.install_import_hook()

import kp_fused_qdq

kp_fused_qdq.install_import_hook()
