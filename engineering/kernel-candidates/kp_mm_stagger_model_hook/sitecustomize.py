"""Isolated J24 + default-OFF stagger GEMM candidate; production files untouched."""
import runpy

runpy.run_path('/opt/deepseek-v41/kernels/prod-j24/hook/sitecustomize.py')

import kp_mm_stagger_hook

kp_mm_stagger_hook.install()
