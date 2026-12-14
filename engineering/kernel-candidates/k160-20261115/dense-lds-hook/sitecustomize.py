"""Keep the production bootstrap order; append only the default-off dense candidate."""
from pathlib import Path
import runpy

ROOT = Path(__file__).resolve().parents[1]
runpy.run_path(str(ROOT.parent / "prod-j34/hook/sitecustomize.py"),run_name="__dense_baseline_bootstrap__")
from dense_lds_hook import install
install()
