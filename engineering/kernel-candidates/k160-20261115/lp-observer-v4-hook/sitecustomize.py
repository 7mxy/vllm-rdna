"""Production bootstrap and bounded target/draft/Markov head observations."""
from pathlib import Path
import runpy

ROOT=Path(__file__).resolve().parents[1]
runpy.run_path(str(ROOT.parent/"prod-j34/hook/sitecustomize.py"),run_name="__lp_observer_v4_baseline__")
from lp_observer_v2 import install
install()
from head_observer_v2 import install as install_head
install_head()
