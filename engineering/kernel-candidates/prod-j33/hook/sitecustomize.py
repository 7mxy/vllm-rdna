"""C2 production J33 hook chain (2026-11-12): frozen J31 chain (via prod-j31 hook) + exact dense 9..16-row kernel
(prod-j33/kp_dense_hook.py + kp_dense_d2.so); prod-j33/kp_shm_reduce.py adds the pipelined RS exchange. Arm j16kxr."""
import runpy

runpy.run_path('/opt/deepseek-v41/kernels/prod-j31/hook/sitecustomize.py')

import kp_dense_hook

kp_dense_hook.install_import_hook()
