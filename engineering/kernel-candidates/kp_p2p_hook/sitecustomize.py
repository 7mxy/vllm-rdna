"""Production J19 chain (unchanged) + kernel-perf additions + P2P stall probe, each default OFF behind its own flag."""
import runpy

runpy.run_path('/opt/deepseek-v41/splitk/stagej19_fix3sel_hook/sitecustomize.py')

import kp_tiled_splitk

kp_tiled_splitk.install_import_hook()

import kp_pack_reduce

kp_pack_reduce.install_import_hook()

import kp_p2p_probe

kp_p2p_probe.install_import_hook()
