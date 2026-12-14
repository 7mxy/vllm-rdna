"""Eager reference chain (stagej18 norm hook) + tie-stable decode top-k (kp_topk_stable, DSV4_KP_TOPK_STABLE=1)."""
import runpy

runpy.run_path('/opt/deepseek-v41/splitk/stagej18_norm_hook/sitecustomize.py')

import kp_topk_stable

kp_topk_stable.install()
