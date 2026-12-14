"""Single-card throughput and raw error check for an optional half-dot expert kernel."""

from pathlib import Path
import sys

from preboot_hs96 import benchmark


if __name__ == "__main__":
    library = Path(__file__).resolve().parents[1] / "iq2port/kern/build/k30_hsfp16/kp_iq_k30_hsfp16.so"
    variants = {
        "1x64-unrolled": (1, 64, True),
        "1x64-half-dot": (1, 64, True, True),
    }
    sys.exit(benchmark(Path(sys.argv[1]), library, variants, (64, 97, 128, 192),
                       approximate=("1x64-half-dot",)))
