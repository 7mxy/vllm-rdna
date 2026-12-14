"""Enable the isolated Step 5 post-import hook only in the replay arm."""

import os
from pathlib import Path
import sys

base_hook = Path("/opt/deepseek-v41/frozen/arhook/sitecustomize.py")
exec(compile(base_hook.read_bytes(), str(base_hook), "exec"))
if os.environ.get("DSV41_C1_TOPK_REPLAY") == "1":
    sys.path.insert(0, "/opt/deepseek-v41/frozen/c1")
    module_name = "vllm.models.deepseek_v41.amd.rocm"
    base_rocm_hook = _HOOKS[module_name]

    def install_replay(module):
        base_rocm_hook(module)
        from topk_replay import install

        install(module)

    _HOOKS[module_name] = install_replay
