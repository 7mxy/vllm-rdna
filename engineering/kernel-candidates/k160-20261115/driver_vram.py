"""Driver-only sampled VRAM ledger; never opens a GPU context."""
import datetime
import json
from pathlib import Path
import threading
import time

PCIS = ("03:00.0", "83:00.0", "86:00.0", "c3:00.0")


def snapshot():
    rows = []
    for pci in PCIS:
        root = Path("/sys/bus/pci/devices") / ("0000:" + pci)
        total = int((root / "mem_info_vram_total").read_text())
        used = int((root / "mem_info_vram_used").read_text())
        if not 0 <= used <= total:
            raise RuntimeError("Invalid VRAM driver reading")
        rows.append(dict(pci=pci, total_bytes=total, driver_used_bytes=used,
                         driver_free_bytes=total-used))
    return dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(), gpus=rows)


class Sampler:
    def __init__(self, out):
        self.out = Path(out)
        self.stop_event = threading.Event()
        self.thread = None
        self.peaks = {}
        self.samples = 0
        self.error = None

    def start(self):
        self.thread = threading.Thread(target=self._sample, daemon=True)
        self.thread.start()
        return self

    def _sample(self):
        try:
            with (self.out / "driver-vram-samples.jsonl").open("x") as stream:
                while not self.stop_event.is_set():
                    value = snapshot()
                    stream.write(json.dumps(value) + "\n")
                    stream.flush()
                    for row in value["gpus"]:
                        if row["driver_used_bytes"] > self.peaks.get(row["pci"], {}).get("driver_used_bytes", -1):
                            self.peaks[row["pci"]] = dict(row, utc=value["utc"])
                    self.samples += 1
                    self.stop_event.wait(0.5)
        except Exception as exc:
            self.error = repr(exc)

    def stop(self):
        self.stop_event.set()
        if self.thread:
            self.thread.join(timeout=10)
        report = dict(sample_interval_s=0.5, samples=self.samples, sampled_driver_peaks=self.peaks,
                      error=self.error, caveat="Sampled total driver usage, not exact transient peak, "
                      "tensor-allocated memory, allocator-reserved memory or graph-private pool accounting.")
        with (self.out / "driver-vram-summary.json").open("x") as stream:
            json.dump(report, stream, indent=2)
        return report
