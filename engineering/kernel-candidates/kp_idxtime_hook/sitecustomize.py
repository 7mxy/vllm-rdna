"""Indexer-vs-attention timing window = full J34 (J25x) chain + kp_indexer_timing. Gated by
DSV4_KP_IDXTIME_DIR (no-op otherwise). Measurement-only, bit-exact. Prod untouched."""
import runpy
runpy.run_path('/opt/deepseek-v41/kernels/kp_j25x_hook/sitecustomize.py')
import sys; sys.path.insert(0, '/opt/deepseek-v41/kernels/kp_shardq')
import kp_indexer_timing
kp_indexer_timing.install_import_hook()
