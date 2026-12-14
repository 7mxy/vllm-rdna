"""Only the authorised supervisor may call this isolated runtime entry point."""
import json
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main():
    state = json.loads((HERE / "attempt/state.json").read_text())
    if state.get("restoration_armed") is not True or state.get("maintenance_authorised") is not True:
        raise RuntimeError("No authorised supervised window")
    command = json.loads((HERE / "runtime-command.json").read_text())
    env = command["env"]
    for key in ("ARM_OUT", "DSV4_K160_PROOF_DIR", "DSV4_CORRECTNESS_PROOF_DIR", "TRITON_CACHE_DIR", "VLLM_CACHE_ROOT", "TMPDIR", "XDG_CACHE_HOME", "TORCH_EXTENSIONS_DIR"):
        Path(env[key]).mkdir(parents=True, exist_ok=True)
    os.execve(command["argv"][0], command["argv"], env)


if __name__ == "__main__":
    main()
