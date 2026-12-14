"""Kernel-perf chain = J25 built from the WORKING copies in $KP (not prod-j24/prod-j25): sealed J19 chain + tiled split-K +
fused quantize + shared-memory reduce (async mode via DSV4_KP_SHM_ASYNC) + exact small-M BLAS replacement (+ profiler).
Every addition is default OFF behind its own flag."""
import runpy

runpy.run_path('/opt/deepseek-v41/splitk/stagej19_fix3sel_hook/sitecustomize.py')

import kp_tiled_splitk

kp_tiled_splitk.install_import_hook()

import kp_fused_qdq

kp_fused_qdq.install_import_hook()

import kp_shm_reduce

kp_shm_reduce.install_import_hook()

import kp_mm_stagger_hook

kp_mm_stagger_hook.install()

import kp_wob_inline

kp_wob_inline.install_import_hook()

import kp_draft_head

kp_draft_head.install_import_hook()

import kp_lmhead_seq

kp_lmhead_seq.install_import_hook()

import kp_attn_split

kp_attn_split.install_import_hook()

import kp_gred_graph

kp_gred_graph.install()

import kp_draft_prof

kp_draft_prof.install_import_hook()

import kp_dense_hook

kp_dense_hook.install_import_hook()

import kp_topk_stable

kp_topk_stable.install()

import kp_dense_chunk

kp_dense_chunk.install_import_hook()

import kp_unpad_resume

kp_unpad_resume.install_import_hook()

import kp_spec_accept

kp_spec_accept.install_import_hook()

import kp_spec_diag

kp_spec_diag.install_import_hook()

import kp_profile

kp_profile.install_import_hook()
