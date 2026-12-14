"""Unmodified production bootstrap plus a default-off numerical observer."""
from pathlib import Path
import runpy

ROOT=Path(__file__).resolve().parents[1]
runpy.run_path(str(ROOT.parent/"prod-j34/hook/sitecustomize.py"),run_name="__lp_observer_baseline__")
from lp_observer import install
install()
