"""Only the authorised supervisor may call this isolated runtime entry point."""
import json
import os
from pathlib import Path
import sys
import ipc_safety

HERE = Path(__file__).resolve().parent


def main(command_path=None):
    state = json.loads((HERE / "attempt/state.json").read_text())
    if state.get("restoration_armed") is not True or state.get("maintenance_authorised") is not True:
        raise RuntimeError("No authorised supervised window")
    template = json.loads((HERE / "runtime-command.json").read_text())
    command = template
    if command_path is not None:
        command_path=Path(command_path).resolve()
        if not command_path.is_relative_to((HERE / "attempt/cells").resolve()):
            raise RuntimeError("Cell command outside owned attempt")
        command=json.loads(command_path.read_text())
        mutable={"ARM_OUT","DSV4_K160_PROOF_DIR","DSV4_CORRECTNESS_PROOF_DIR","J46_EVIDENCE_DIR","J46_CONTROL","KP_A2A_KEY"}
        if command["argv"]!=template["argv"] or set(command["env"])!=set(template["env"]):
            raise RuntimeError("Cell changed numerical command/environment keys")
        if any(command["env"][key]!=value for key,value in template["env"].items() if key not in mutable):
            raise RuntimeError("Cell changed protected runtime environment")
        for key in mutable-{"KP_A2A_KEY"}:
            if not Path(command["env"][key]).resolve().is_relative_to(command_path.parent):
                raise RuntimeError("Cell output/control path escapes isolated cell")
    env = command["env"]
    ipc_safety.ownership(env)
    for value in ipc_safety.generated_paths(env["VLLM_RPC_BASE_PATH"])[0].values():
        ipc_safety.byte_check(value)
    for key in ("ARM_OUT", "DSV4_K160_PROOF_DIR", "DSV4_CORRECTNESS_PROOF_DIR", "TRITON_CACHE_DIR", "VLLM_CACHE_ROOT", "TMPDIR", "XDG_CACHE_HOME", "TORCH_EXTENSIONS_DIR"):
        Path(env[key]).mkdir(parents=True, exist_ok=True)
    os.execve(command["argv"][0], command["argv"], env)


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv)>1 else None)
