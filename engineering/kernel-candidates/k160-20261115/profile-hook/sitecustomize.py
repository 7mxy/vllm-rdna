"""Unchanged J36 math with bounded measurement hooks, not numerical-study hooks."""
import os
from pathlib import Path
import runpy

ROOT=Path(__file__).resolve().parents[1]
os.environ["DSV4_KP_PROFILE"]="0"
os.environ["DSV4_KP_CENSUS"]="0"
runpy.run_path(str(ROOT.parent/"prod-j34/hook/sitecustomize.py"),run_name="__bounded_profile_baseline__")
from bounded_profile16 import install_import_hook
install_import_hook()
