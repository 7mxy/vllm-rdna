"""Kernel-perf chain for 1024-row prefill chunks: kp_rows and kp_rowtile must install BEFORE the production J19 chain
imports their target modules; then tiled split-K + fused quantize + shared-memory reduce (+ profiler)."""
import runpy

import kp_rows

kp_rows.install_import_hook()

import kp_rowtile

kp_rowtile.install_import_hook()

runpy.run_path('/opt/deepseek-v41/splitk/stagej19_fix3sel_hook/sitecustomize.py')

import kp_tiled_splitk

kp_tiled_splitk.install_import_hook()

import kp_fused_qdq

kp_fused_qdq.install_import_hook()

import kp_shm_reduce

kp_shm_reduce.install_import_hook()

import kp_profile

kp_profile.install_import_hook()
