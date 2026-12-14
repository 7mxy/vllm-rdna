"""C2 production J29 hook chain (2026-11-12): frozen J26 chain (J25 + exact lm_head) + one batched decode-attention launch
per layer with the single-query split count (prod-j29/kp_attn_split.py + kp_attn_ka1.so, DSV4_KP_ATTN_BATCHED=1).
J28's small-matmul hook comes from prod-j28 on PYTHONPATH. Qualified as arm j16kx8."""
import runpy

runpy.run_path('/opt/deepseek-v41/kernels/prod-j26/hook/sitecustomize.py')

import kp_attn_split

kp_attn_split.install_import_hook()
