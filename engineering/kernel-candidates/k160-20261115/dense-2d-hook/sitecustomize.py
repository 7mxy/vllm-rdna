"""Unchanged production bootstrap followed by the default-off large-row candidate."""
from pathlib import Path
import runpy

ROOT=Path(__file__).resolve().parents[1]
runpy.run_path(str(ROOT.parent/"prod-j34/hook/sitecustomize.py"),run_name="__large_dense_baseline__")
from dense_2d_hook import install
install()
