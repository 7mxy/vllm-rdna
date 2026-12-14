"""Production bootstrap plus the active GPU-runner logprob observer."""
from pathlib import Path
import runpy

ROOT=Path(__file__).resolve().parents[1]
runpy.run_path(str(ROOT.parent/"prod-j34/hook/sitecustomize.py"),run_name="__lp_observer_v2_baseline__")
from lp_observer_v2 import install
install()
