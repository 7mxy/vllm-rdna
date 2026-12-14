"""Pinned original layer trace plus bounded live Python-forward visit records."""
import hashlib
from pathlib import Path

path=Path(__file__).resolve().parents[1]/"layer-observer-hook/layer_observer.py"
if hashlib.sha256(path.read_bytes()).hexdigest()!="b8d838a517b16dc4ce42030c915d20917d3e707f3387a18260cf18d547c9ec5d":
    raise RuntimeError("Layer observer reference changed")
source=path.read_text().replace('_completed=set()','_completed=set()\n_visited=set()')
old='    def forward(self,*args,**kwargs):\n'
new='''    def forward(self,*args,**kwargs):
        control_now=out/"logprob-observer-control.txt"
        if control_now.exists():
            label_now=control_now.read_text().strip()
            key=(label_now,self.layer_idx)
            if key not in _visited and len(_visited)<4096:
                _visited.add(key)
                x_now=args[0] if args else kwargs["x"]
                p_now=args[1] if len(args)>1 else kwargs["positions"]
                with (out/("layer-visit-"+str(os.getpid())+".jsonl")).open("a") as stream:
                    stream.write(json.dumps(dict(label=label_now,layer=self.layer_idx,input_shape=list(x_now.shape),
                        positions_shape=list(p_now.shape),class_name=type(self).__module__+"."+type(self).__name__))+"\\n")
'''
if source.count(old)!=1:
    raise RuntimeError("Live layer visit derivation mismatch")
source=source.replace(old,new)
exec(compile(source,__file__,"exec"),globals())
