"""Production math plus explicit eager layer-observer coverage diagnostics."""
from pathlib import Path
import runpy

ROOT=Path(__file__).resolve().parents[1]
runpy.run_path(str(ROOT.parent/"prod-j34/hook/sitecustomize.py"),run_name="__layer_observer_v2_baseline__")
from lp_observer_v2 import install
install()
from head_observer_v2 import install as install_head
install_head()
from layer_observer_v2 import install as install_layer
install_layer()
