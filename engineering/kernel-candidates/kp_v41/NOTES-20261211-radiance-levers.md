# 2026-12-11 radiance-inspired decode levers (V4.1 IQ2_XS, 4x V620, vLLM 0.34 + kp_v41)

All exact (bit-identical outputs; parity, 4/4 texts, long logprobs, built-in bitwise self-checks). Controls (same config, 4 runs):
c1 30.6-30.9, c2 (overlap agg) 45.7-47.1, prefill 32K 503-514 tok/s.

| Arm | Change | c1 | c2ov | pf 32K |
|---|---|---|---|---|
| FT54 | kp_gred2 fused 2-kernel all-reduce, gf2 (per-block system fence) | 30.7/30.6 | 45.43 | 461 (-10%) |
| FT56 | gf3 (agent-scope block fence) | 31.0/30.8 | 45.38 | 505 |
| FT57 | DSV4_KP_IQ_NOZERO_UP (2 dead zero fills/layer) | 30.6/30.5 | 46.56 | 504 |
| FT58 | gf3 + NOZERO | 31.2/30.7 | 47.33 | 509 |
| FT59 | + mhc m3 UNROLL | 30.9/31.1 | 46.57 | 516 |
| FT60a | mhc m5 KP_MHC_SPLIT4 alone | 31.7/31.6 | 47.29 | 494 |
| FT60b | SPLIT4 + gf3 + NOZERO -> PROD 2026-12-11 | 32.1/32.4 | 49.51 | 509 |

Findings
- radiance chained launches (no AQL barrier bit, queue completion counter) need their own AQL dispatcher: not usable inside HIP graphs.
  Removing ~160 small kernels/cycle (all-reduce 4->2) is worth <=0.5%: graph launch gaps are not the c1 limiter.
- FT48 trace: kp_mhc mhc_pre_delayed = ~70 us x 2/layer at c1. m1 runs one block per token row (4 blocks) and is flat ~47 us in T
  (per-block bound). m4/m5 SPLIT4: one thread per (row, mix, original stride stream) with 16 loads in flight + parallel per-row /
  per-column epilogue: 27.7 us, bitwise vs m1 (G15, 21 cases). = the +3% c1 lever.
- radiance DSpark block drafter = same one-pass shape as our DSpark 3; adaptive depth is off by default there; nothing to take.
- Fused gred prefill regression (FT54) came from __threadfence_system in every block before the last-block counter (L2 writeback per
  block); agent scope is enough (slot stores were already system-fenced).

Files: gred2/kp_gred_fused.cu (op kp_gred2), kp_v41_reduce.py (DSV4_KP_GRED_FUSED), kp_v41_iq.py (DSV4_KP_IQ_NOZERO_UP),
mhc/kp_mhc.cu (KP_MHC_UNROLL / SPLIT3 / SPLIT4 / DEBUG_PARTIAL_ONLY), mhc/bench_mhc{3,4,6}.py + mhc_window*.sh (guarded GPU windows),
kp_v41_optrace.py (DSV4_KP_OPTRACE: TorchDispatchMode op attribution for one eager decode forward).
