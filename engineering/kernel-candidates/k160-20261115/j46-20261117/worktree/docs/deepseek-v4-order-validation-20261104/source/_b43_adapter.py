"""Load unchanged existing diagnostic helpers under distinct module names."""
import importlib.util
from pathlib import Path
import sys

OLD = Path(__file__).resolve().parent.parent / 'claude-performance'


def original(name):
    alias = '_original_' + name
    if alias not in sys.modules:
        spec = importlib.util.spec_from_file_location(alias, OLD / (name + '.py'))
        module = importlib.util.module_from_spec(spec)
        sys.modules[alias] = module
        spec.loader.exec_module(module)
    return sys.modules[alias]
