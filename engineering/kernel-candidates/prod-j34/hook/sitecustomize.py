"""C2 production J34 hook chain (2026-11-12): frozen J33 chain + row-chunked prefill dense partials (memory only, exact;
prod-j34/kp_dense_chunk.py, DSV4_KP_DENSE_CHUNK_ROWS=128). Arm j16kxz."""
import runpy

runpy.run_path('/opt/deepseek-v41/kernels/prod-j33/hook/sitecustomize.py')

import kp_dense_chunk

kp_dense_chunk.install_import_hook()
