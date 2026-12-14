"""Production bootstrap plus a separately sealed default-off additive tail policy."""
from pathlib import Path
import runpy

ROOT=Path(__file__).resolve().parents[1]
runpy.run_path(str(ROOT.parent/"prod-j34/hook/sitecustomize.py"),run_name="__dense_tail_candidate__")
from dense_tail_hook import install
install()
