"""Driver-level per-GPU VRAM snapshot, without opening a GPU context.

Used/free are driver readings, NOT tensor-allocated/reserved/peak measurements.
"""
import datetime
import json
from pathlib import Path
import sys


def snapshot():
    rows = []
    for pci in ('03:00.0', '83:00.0', '86:00.0', 'c3:00.0'):
        root = Path('/sys/bus/pci/devices') / ('0000:' + pci)
        total = int((root / 'mem_info_vram_total').read_text())
        used = int((root / 'mem_info_vram_used').read_text())
        if not 0 <= used <= total:
            raise RuntimeError('Invalid driver VRAM readings')
        rows.append(dict(pci=pci, total_bytes=total, driver_used_bytes=used, driver_free_bytes=total - used))
    return dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(), gpus=rows,
                caveat='Driver readings only; tensor allocation, allocator reservation and peak live memory are not measured here.')


if __name__ == '__main__':
    result = snapshot()
    if len(sys.argv) > 1:
        with Path(sys.argv[1]).open('x') as stream:
            json.dump(result, stream, indent=2)
    print(json.dumps(result), flush=True)
