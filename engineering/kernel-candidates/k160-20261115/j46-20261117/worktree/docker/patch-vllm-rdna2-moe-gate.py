from pathlib import Path

p = Path(
    "/usr/local/lib/python3.12/dist-packages/vllm/model_executor/layers/"
    "fused_moe/experts/gpt_oss_triton_kernels_moe.py"
)
s = p.read_text()
if "VLLM_RDNA2_ENABLE_OAI_TRITON_MOE" not in s:
    if "import os\n" not in s:
        s = s.replace("import torch\n", "import os\n\nimport torch\n", 1)
    old = "        return on_gfx9() or on_gfx1x()\n"
    new = (
        "        if on_gfx9() or on_gfx1x():\n"
        "            return True\n\n"
        "        # Experimental V620/RDNA2 lane. The DeepSeek-V4 MXFP4 Triton path\n"
        "        # is explicitly opt-in because gfx10xx is not validated upstream.\n"
        "        return os.getenv(\"VLLM_RDNA2_ENABLE_OAI_TRITON_MOE\", \"0\") == \"1\"\n"
    )
    if old not in s:
        raise SystemExit(f"target line not found in {p}")
    s = s.replace(old, new, 1)
    p.write_text(s)
s = p.read_text()
if "VLLM_RDNA2_ENABLE_OAI_TRITON_MOE" not in s or "import os" not in s:
    raise SystemExit(f"RDNA2 MoE gate patch did not apply to {p}")
