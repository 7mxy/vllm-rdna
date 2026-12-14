"""Re-run CPU row/forward preservation tests with live-visit instrumentation."""
from pathlib import Path

path=Path(__file__).resolve().parent/"test_layer_observer_cpu16.py"
source=path.read_text().replace('layer-observer-hook/layer_observer.py','layer-observer-v2-hook/layer_observer_v2.py')
source=source.replace('TEST-LAYER-OBSERVER-CPU-20261116.json','TEST-LAYER-OBSERVER-V2-CPU-20261116.json')
exec(compile(source,str(path),"exec"),dict(__file__=str(path),__name__="__main__"))
