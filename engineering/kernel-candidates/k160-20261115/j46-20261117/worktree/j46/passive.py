"""Future-window sysfs-only sampling and owned-cgroup worker identities."""
import json
import os
from pathlib import Path
import threading
import time


class Sampler:
    def __init__(self, out, driver):
        self.out, self.driver = out, driver
        self.stop_event = threading.Event()
        self.error = None
        self.peak = {}
        self.samples = 0
    def start(self):
        self.thread = threading.Thread(target=self.loop, daemon=True)
        self.thread.start()
        return self
    def loop(self):
        try:
            with (self.out / "driver-utilisation.jsonl").open("x") as stream:
                while not self.stop_event.is_set():
                    row = self.driver.snapshot()
                    for gpu in row["gpus"]:
                        path = Path("/sys/bus/pci/devices") / ("0000:"+gpu["pci"]) / "gpu_busy_percent"
                        gpu["gpu_busy_percent"] = int(path.read_text()) if path.exists() else None
                        self.peak[gpu["pci"]] = max(self.peak.get(gpu["pci"],0), gpu["driver_used_bytes"])
                    stream.write(json.dumps(row)+"\n")
                    stream.flush()
                    self.samples += 1
                    self.stop_event.wait(0.5)
        except Exception as exc:
            self.error = repr(exc)
    def stop(self):
        self.stop_event.set()
        self.thread.join(timeout=10)
        (self.out / "driver-utilisation-summary.json").write_text(json.dumps(dict(
            samples=self.samples, interval_s=0.5, peak_driver_used=self.peak, error=self.error,
            caveat="Sampled driver total, not exact transient/tensor/allocator peak; GPU busy is not memory traffic"), indent=2))
        if self.error:
            raise RuntimeError(self.error)


def workers():
    group = Path("/proc/self/cgroup").read_text().strip().split("::",1)[1]
    boot = next(int(line.split()[1]) for line in Path("/proc/stat").read_text().splitlines() if line.startswith("btime "))
    result = {}
    for path in Path("/proc").iterdir():
        if not path.name.isdigit():
            continue
        try:
            title = (path / "cmdline").read_bytes().split(b"\0")[0].decode()
            cg = (path / "cgroup").read_text().strip().split("::",1)[1]
            if not title.startswith("VLLM::Worker_TP") or not (cg == group or cg.startswith(group+"/")):
                continue
            ticks = int((path / "stat").read_text().rsplit(")",1)[1].split()[19])
            result[path.name] = dict(pid=int(path.name), title=title, start_ticks=ticks,
                                     born=boot+ticks/os.sysconf("SC_CLK_TCK"))
        except (OSError, ValueError, IndexError):
            continue
    if len(result) != 4 or {r["title"] for r in result.values()} != {f"VLLM::Worker_TP{i}_EP{i}" for i in range(4)}:
        raise RuntimeError("Expected exactly four owned experimental workers")
    return result
