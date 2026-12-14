"""Kernel-perf chain with larger prefill chunks: kp_rows must install BEFORE the production J19 chain imports its modules."""
import runpy

import kp_rows

kp_rows.install_import_hook()

runpy.run_path('/opt/deepseek-v41/splitk/stagej19_fix3sel_hook/sitecustomize.py')

import kp_tiled_splitk

kp_tiled_splitk.install_import_hook()

import kp_pack_reduce

kp_pack_reduce.install_import_hook()

import kp_fused_qdq

kp_fused_qdq.install_import_hook()

import kp_profile

kp_profile.install_import_hook()
