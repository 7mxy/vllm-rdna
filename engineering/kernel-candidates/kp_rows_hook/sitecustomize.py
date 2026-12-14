"""Window chain = kp_rows (resize graph-safe canonical reduce buffers for mnbt>512) + full J34 chain.
kp_rows MUST install its import hook BEFORE the J34 chain imports stageh_canonical_tp, so install it first,
then runpy the prod J34 sitecustomize. Gated by DSV4_KP_MAX_ROWS>512 (no-op otherwise)."""
import kp_rows
kp_rows.install_import_hook()
import runpy
runpy.run_path('/opt/deepseek-v41/kernels/kp_j25x_hook/sitecustomize.py')
