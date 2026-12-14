"""Frozen J24 + exact stagger GEMM; user-approved production J25."""
import runpy

runpy.run_path('/opt/deepseek-v41/kernels/prod-j24/hook/sitecustomize.py')

import kp_mm_stagger_hook

kp_mm_stagger_hook.install()
