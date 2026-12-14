"""Kernel 7.0 P2P trial chain: production J19 chain + tiled split-K + packed reduce + fused quantize + P2P stall probe."""
import runpy

runpy.run_path('/opt/deepseek-v41/splitk/stagej19_fix3sel_hook/sitecustomize.py')

import kp_tiled_splitk

kp_tiled_splitk.install_import_hook()

import kp_pack_reduce

kp_pack_reduce.install_import_hook()

import kp_fused_qdq

kp_fused_qdq.install_import_hook()

import kp_p2p_probe

kp_p2p_probe.install_import_hook()
