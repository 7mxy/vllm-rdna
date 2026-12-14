"""ShardQ hook window chain = full J34 chain + kp_shardq_hook (+ kp_a2a on path). Prepend AHEAD of kp_j25x_hook.
Gated by DSV4_KP_SHARDQ_RT / DSV4_KP_SHARDQ (no-op otherwise). Prod untouched."""
import runpy, sys
runpy.run_path('/opt/deepseek-v41/kernels/kp_j25x_hook/sitecustomize.py')
sys.path.insert(0, '/opt/deepseek-v41/kernels/kp_a2a')
sys.path.insert(0, '/opt/deepseek-v41/kernels/kp_shardq')
import kp_shardq_hook
kp_shardq_hook.install_import_hook()
