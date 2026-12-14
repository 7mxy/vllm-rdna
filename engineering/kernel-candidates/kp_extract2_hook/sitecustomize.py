"""Extraction window chain = the full prod J34 chain + the drafter-extraction tap (kp_extract2).
Prepend this dir AHEAD of kp_j25x_hook on PYTHONPATH; kp_j25x_hook must still be on PYTHONPATH so the
kp_* modules resolve. Gated: kp_extract2 is a no-op unless DSV4_KP_EXTRACT2_DIR is set. Prod is untouched."""
import runpy
# full prod J34 hook chain (its kp_* imports resolve via kp_j25x_hook already on PYTHONPATH)
runpy.run_path('/opt/deepseek-v41/kernels/kp_j25x_hook/sitecustomize.py')
# then the extraction tap on top
import kp_extract2
kp_extract2.install_import_hook()
