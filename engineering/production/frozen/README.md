2026-12-10b: same as 20261210-rollout-prefix plus kp_v41_attn_replay.py (FT46f) and its DSV4_KP_ATTN_REPLAY hook.

Frozen copy of the Python code prod (dsv4-c2, V4.1 cand3 low-RAM sc4k + exact prefix caching) imported at the 2026-12-09 21:52Z
rollout, made 2026-12-10 so prod no longer loads the live lab trees that later lab work edits.
- kp_v41/: /opt/deepseek-v41/kernels/kp_v41/*.py minus files added after the rollout (kp_v41_early, kp_v41_attn_replay,
  kp_v41_attnkey_probe, kp_v41_lookahead_probe); kp_v41_iq.py = kp_v41_iq.py.bak-20261210-early (pre early-reads edit).
- arm0hook/sitecustomize.py = arm0/hook/sitecustomize.py.bak-20261209-lookahead (state at rollout), sys.path -> this copy.
- arhook/, arlib/: /opt/deepseek-v41/ar-opt/hook + lib, paths -> this copy. c1hook/, c1/: C1-step5 hook + topk_replay.py.
- Not copied (immutable build outputs, referenced by absolute path): kernel .so files (IQ k29_hsout, gemv g1, mhc m1, route,
  kp_a2a a1, splitk prototype0a), vllm tree /opt/deepseek-v41/vllm-rdna (unchanged by lab work since rollout).
- k29_hsout source recovered: kp_v41/iq2port/kern/kp_iq.cu.k29-source (sha256 0c45b141 == build record), git 9f05688.
Launcher: /opt/deepseek-v41/ar-opt/finetune/C1-step5/rollout-frozen (apply.sh / rollback.sh). Do not edit files here.

## 20261211-engbatch (Claude 2026-12-11)
= 20261210b-attn-replay + kp_v41/kp_v41_engram_nvme.py from the lab (adds DSV4_KP_ENGRAM_NVME_BATCH=1 batched exact read and
decode split logging; with BATCH unset behaviour is identical to 20261210b). Hook paths rewritten to this dir.
Launcher: /opt/deepseek-v41/ar-opt/finetune/C1-step5/rollout-frozen-engbatch (apply.sh / rollback.sh -> rollout-frozen-attn).
Evidence: FT53 parity PASS 4/4, c1 30.8/31.0 c2 44.0/46.15 (control 29.5/30.3, 42.3/44.5); FT53r repeat.

## 20261211b-mhc4 (Claude 2026-12-11)
= 20261211-engbatch + three exact decode trims (all env-gated; unset = identical to 20261211-engbatch):
- kp_v41/kp_v41_reduce.py: DSV4_KP_GRED_FUSED=1 -> kp_gred2 2-kernel all-reduce (lib kp_gred/build/gf3/kp_gred_gf3.so, sha 733cca8e,
  default in this copy). Same protocol/arithmetic; 64 eager calls self-checked vs CPU ordered sum (fail closed).
- kp_v41/kp_v41_iq.py: DSV4_KP_IQ_NOZERO_UP=1 -> gate/up MoE buffers torch.empty (only local-route rows are read); act self-checks on
  the local prefix only.
- mHC: DSV4_KP_MHC_LIB=kp_v41/mhc/build/m5/kp_mhc_m5.so (sha 73933e8f) + KP_MHC_SPLIT4=1 -> wide partial + parallel-epilogue finish at
  T<=8 (G15: bitwise vs m1 on 21 cases; 47.5 -> 27.7 us); T>8 = the m1 kernel.
Evidence FT60b: parity PASS, 4/4 texts, long rc0, c1 32.1/32.4, c2ov 49.51, prefill 412/528/509 (controls c1 30.6-30.9, c2ov 45.7-47.1).
Launcher: /opt/deepseek-v41/ar-opt/finetune/C1-step5/rollout-frozen-mhc4 (apply.sh / rollback.sh -> rollout-frozen-engbatch).

## 20261213-combo (Claude 2026-12-13)
= 20261211b-mhc4 + three lab files (all new behaviour env-gated; unset = identical to 20261211b-mhc4):
- kp_v41/kp_v41_iq.py: DSV4_KP_IQ_H5_GY=N -> moe_gemv_h5g (grid over active expert groups, lib iq2port/kern_h5g/build/k32_h5g, sha 78efc676),
  first 16 eager calls bitwise-checked vs moe_gemv_h5 (mismatch -> h5g off). Also carries env-gated DECSPLIT / IQ_EARLY code (off).
- kp_v41/kp_v41_engram_nvme.py: DSV4_KP_ENGRAM_NVME_PAR=N (same bytes, one parallel read pass).
- kp_v41/kp_v41_decsplit.py: imported only with DSV4_KP_IQ_DECSPLIT=1 (off).
- kp_v41_reduce.py kept from 20261211b-mhc4 (gf3 fused all-reduce, prod-proven).
Launcher: /opt/deepseek-v41/launchers (apply.sh / rollback.sh -> rollout-frozen-mhc4-wsm2).
Evidence: FT93b (lab tree, gf2 reduce) parity PASS, 4/4 texts, prefix/tools rc0, c1 32.4/32.6, c2 47.9, c4 42.5, prefill 418/547/536, KV 478K.
