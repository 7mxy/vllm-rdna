#!/bin/bash
# restore the drop-in that was live before apply.sh (rollout-frozen-mhc4-lmb128)
D=~/.config/systemd/user/dsv4-c2.service.d; R=/opt/deepseek-v41/ar-opt/finetune/C1-step5/rollout-frozen-mhc4-wsm2
cp $R/backup-zzz-v41-c1-topk-replay.conf $D/zzz-v41-c1-topk-replay.conf && systemctl --user daemon-reload && systemctl --user reset-failed dsv4-c2 2>/dev/null; systemctl --user restart --no-block dsv4-c2
