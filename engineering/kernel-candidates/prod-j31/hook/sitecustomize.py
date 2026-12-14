"""C2 production J31 hook chain (2026-11-12): frozen J29 chain + in-graph canonical reduces on the GPU-only ordered reduce
(prod-j31/kp_gred_graph.py, DSV4_KP_GRED_GRAPH=1; uses prod-j30/kp_shm_reduce.GpuExchange + kp_gred_g2.so). Arm j16kxd."""
import runpy

runpy.run_path('/opt/deepseek-v41/kernels/prod-j29/hook/sitecustomize.py')

import kp_gred_graph

kp_gred_graph.install()
