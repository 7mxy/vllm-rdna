"""Production bootstrap with default-off post-capture allocator reclamation."""
from pathlib import Path
import runpy

ROOT=Path(__file__).resolve().parents[1]
runpy.run_path(str(ROOT.parent/"prod-j34/hook/sitecustomize.py"),run_name="__cache_release_study__")
from cache_release import install
install()
