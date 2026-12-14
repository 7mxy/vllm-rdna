"""Production bootstrap plus an explicitly default-off native-BLAS diagnostic."""
from pathlib import Path
import runpy

ROOT=Path(__file__).resolve().parents[1]
runpy.run_path(str(ROOT.parent/"prod-j34/hook/sitecustomize.py"),run_name="__hc_determinism_diagnostic__")
from hc_head_deterministic import install
install()
