"""Focused same-boot131K repeats under the pinned owned-window lifecycle."""
import hashlib
from pathlib import Path

path = Path(__file__).resolve().parent/"long_decode_window.py"
if hashlib.sha256(path.read_bytes()).hexdigest() != "e605b49e0bfe147964d48d7b2c903b9bac58fd743437aec34f186069dabb0788":
    raise RuntimeError("Long-decode controller changed")
source = path.read_text()
old = '''        for repeat in range(3):
            subprocess.run([VENV,"-B",str(ROOT/"matched_decode.py"),"http://127.0.0.1:18321",str(OUT/("matched-r"+str(repeat)+".json"))],check=True,timeout=300)
        subprocess.run([VENV,"-B",str(ROOT/"long_decode16.py"),"http://127.0.0.1:18321",str(OUT/"long-decode")],check=True,timeout=2400)'''
new = '''        for repeat in range(2):
            subprocess.run([VENV,"-B",str(ROOT/"long_decode_focus16.py"),"http://127.0.0.1:18321",str(OUT/("focus-r"+str(repeat)))],check=True,timeout=1200)'''
if source.count(old) != 1:
    raise RuntimeError("Focused window derivation mismatch")
source = source.replace(old,new)
source = source.replace('"long_decode_window.py", "long_decode16.py",',
    '"long_focus_window16.py", "long_decode_focus16.py", "long_decode_window.py", "long_decode16.py",')
source = source.replace('Different8Kwarmup; three matched-decode repetitions; controlled59K/131K/200K native-chat512maxoutput',
    'Different8Kwarmup; two identical131K native-chat512maxoutput repetitions; prefix-cache-off discrimination, not a performance comparison')
exec(compile(source,str(path),"exec"),dict(__file__=str(path),__name__="__main__"))
