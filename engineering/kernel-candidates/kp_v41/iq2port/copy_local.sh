#!/usr/bin/env bash
# 2026-11-21 (project owner: nothing should load from the NAS). Copy the IQ2_XS GGUF shards to local disks (split: SATA + NVMe; copies only).
set -e
for i in 2 3 4; do rsync -a --no-perms /opt/deepseek-v41/cold-storage/models/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS-0000${i}-of-00006.gguf /opt/deepseek-v41/model-storage/models/V41-IQ2XS-gguf-local/; echo "shard $i -> SATA $(date -u +%T)"; done
for i in 1 5; do rsync -a --no-perms /opt/deepseek-v41/cold-storage/models/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS-0000${i}-of-00006.gguf /opt/deepseek-v41/archive/models-local/V41-IQ2XS-gguf-local/; echo "shard $i -> NVMe $(date -u +%T)"; done
echo COPY DONE
