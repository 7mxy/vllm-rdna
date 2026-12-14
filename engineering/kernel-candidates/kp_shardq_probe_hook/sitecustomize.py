"""ShardQ shape-probe window chain = full J34 chain + kp_shardq_probe. Prepend AHEAD of kp_j25x_hook; gated by
DSV4_KP_SHARDQ_PROBE_DIR (no-op otherwise). Prod untouched."""
import runpy
runpy.run_path('/opt/deepseek-v41/kernels/kp_j25x_hook/sitecustomize.py')
import sys; sys.path.insert(0, '/opt/deepseek-v41/kernels/kp_shardq')
import kp_shardq_probe
kp_shardq_probe.install_import_hook()
