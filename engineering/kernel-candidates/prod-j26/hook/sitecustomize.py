"""C2 production J26 hook chain (2026-11-12): frozen J25 chain + exact fast lm_head for target and draft
(prod-j26/kp_lmhead_seq.py + prod-j26/kp_mm_sqa1.so, sha-checked). Qualified as arm j16kx2."""
import runpy

runpy.run_path('/opt/deepseek-v41/kernels/prod-j25/hook/sitecustomize.py')

import kp_lmhead_seq

kp_lmhead_seq.install_import_hook()
