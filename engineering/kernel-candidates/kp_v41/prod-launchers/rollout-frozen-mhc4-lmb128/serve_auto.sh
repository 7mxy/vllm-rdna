#!/bin/bash
# 2026-12-09 (Claude) low-RAM branch -> sc4k + LFU + exact prefix caching (FT40).
# 2026-12-04 fuse12: + kp_route r4 prep2+combine fusions (DSV4_KP_IQ_ROUTE2=1 IQ_COMBINE2=1); FT11b 4/4 texts identical, parity PASS, c1 +5%.
# Prod launcher for kernel 6.8.0-147 or 7.3.4 (clean cmdline + amdgpu.ras_enable=0), 2026-12-03.
# >= 240 GiB RAM: full cand3. Less: low-RAM cand3 (Engram rows from NVMe, PINPOOL 2; bit-exact, ~5% slower decode).
# Both add --no-enable-extensible-kv-cache: 7.x supports the extensible KV cache, which breaks the kp_idx indexer
# during graph capture (page faults). On 6.8 the flag changes nothing.
K=/opt/deepseek-v41/rebase-evidence/prod/k734
gib=$(awk '/MemTotal/{print int($2/1048576)}' /proc/meminfo)
echo "[serve_auto] $(date -u +%FT%TZ) kernel $(uname -r) MemTotal ${gib} GiB"
if [ "$gib" -ge 240 ]; then
  echo "[serve_auto] -> full cand3"
  exec bash /opt/deepseek-v41/ar-opt/finetune/C1-step5/rollout/cand3_full.sh
else
  echo "[serve_auto] -> low-RAM cand3"
  exec bash /opt/deepseek-v41/ar-opt/finetune/C1-step5/rollout-frozen-mhc4-lmb128/cand3_lowram_sc4k_prefix.sh
fi
