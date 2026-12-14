"""Indexer-vs-attn timing over the FULL prod J34 chain + kp_indexer_timing. Gated by DSV4_KP_IDXTIME_DIR
(no-op otherwise). Measurement-only, bit-exact (mirrors _sparse_indexer_and_attn body + CUDA-event timers)."""
import runpy
runpy.run_path('/opt/deepseek-v41/kernels/prod-j34/hook/sitecustomize.py')
import sys; sys.path.insert(0, '/opt/deepseek-v41/kernels/kp_shardq')
import kp_indexer_timing
kp_indexer_timing.install_import_hook()
