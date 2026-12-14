from pathlib import Path


path = Path(
    "/usr/local/lib/python3.12/dist-packages/vllm/model_executor/"
    "layers/mamba/gdn/qwen_gdn_linear_attn.py"
)
text = path.read_text()
if "import os\n" not in text:
    text = text.replace("from typing import Literal\n\n", "from typing import Literal\n\nimport os\n")

old = """        if attn_metadata_raw is None:
            v_dim = core_attn_out.shape[-1] * core_attn_out.shape[-2]
            self._warmup_prefill_kernels(qkvz, v_dim)
            return
"""
new = """        if attn_metadata_raw is None:
            if os.environ.get("VLLM_RDNA2_SKIP_QWEN_GDN_PROFILE_WARMUP", "0") == "1":
                logger.info("Skipping Qwen GDN profile warmup for layer %s", self.prefix)
                return
            v_dim = core_attn_out.shape[-1] * core_attn_out.shape[-2]
            self._warmup_prefill_kernels(qkvz, v_dim)
            return
"""
if old not in text:
    raise SystemExit("ROCm Qwen GDN profile warmup block not found")
text = text.replace(old, new)

old = """        if attn_metadata_raw is None:
            self._warmup_prefill_kernels(mixed_qkv, 0)
            return
"""
new = """        if attn_metadata_raw is None:
            if os.environ.get("VLLM_RDNA2_SKIP_QWEN_GDN_PROFILE_WARMUP", "0") == "1":
                logger.info("Skipping Qwen GDN profile warmup for layer %s", self.prefix)
                return
            self._warmup_prefill_kernels(mixed_qkv, 0)
            return
"""
if old not in text:
    raise SystemExit("generic Qwen GDN profile warmup block not found")
text = text.replace(old, new)

path.write_text(text)
print("patched Qwen GDN profile warmup skip gate")
