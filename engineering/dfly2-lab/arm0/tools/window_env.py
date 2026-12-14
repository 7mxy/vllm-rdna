"""Emit NUL-delimited systemd environment arguments referenced by a launcher.
Uses only the standard library so service PATH differences cannot drop settings.
"""
import os
from pathlib import Path
import re
import sys

source = Path(sys.argv[1]).read_text()
names = sorted(set(re.findall(r'\$\{([A-Z][A-Z0-9_]*)', source)))
if not names:
    raise SystemExit('No launcher environment references found; refusing empty forwarding')
for name in names:
    if name in os.environ:
        sys.stdout.buffer.write(('--setenv=' + name + '=' + os.environ[name]).encode() + b'\0')
