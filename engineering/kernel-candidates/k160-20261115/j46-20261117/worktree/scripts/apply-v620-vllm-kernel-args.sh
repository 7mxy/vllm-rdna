#!/usr/bin/env bash
set -euo pipefail

grub_file=/etc/default/grub
backup="/etc/default/grub.v620-vllm.$(date -u +%Y%m%d-%H%M%S).bak"
required=(
  amdgpu.pcie_gen_cap=0x00070007
  amdgpu.aspm=0
  amdgpu.runpm=0
  amdgpu.gpu_recovery=1
  amdgpu.noretry=1
  amd_iommu=on
  iommu=pt
)

if [[ $EUID -ne 0 ]]; then
  echo "Run with sudo: sudo $0" >&2
  exit 1
fi

cp -a "$grub_file" "$backup"

python3 - "$grub_file" "${required[@]}" <<'PY'
import re
import sys
from pathlib import Path

path = Path(sys.argv[1])
required = sys.argv[2:]
text = path.read_text()
pattern = re.compile(r'^(GRUB_CMDLINE_LINUX_DEFAULT=)"([^"]*)"', re.M)
match = pattern.search(text)
if not match:
    raise SystemExit("GRUB_CMDLINE_LINUX_DEFAULT not found")

tokens = match.group(2).split()
for item in required:
    key = item.split("=", 1)[0]
    tokens = [t for t in tokens if t.split("=", 1)[0] != key]
    tokens.append(item)

replacement = f'{match.group(1)}"{" ".join(tokens)}"'
path.write_text(pattern.sub(replacement, text, count=1))
PY

if command -v update-grub >/dev/null 2>&1; then
  update-grub
elif command -v grub-mkconfig >/dev/null 2>&1; then
  grub-mkconfig -o /boot/grub/grub.cfg
else
  echo "Neither update-grub nor grub-mkconfig found; update bootloader manually." >&2
  exit 1
fi

echo "Backed up $grub_file to $backup"
echo "Reboot, then verify with:"
echo "  cat /proc/cmdline"
