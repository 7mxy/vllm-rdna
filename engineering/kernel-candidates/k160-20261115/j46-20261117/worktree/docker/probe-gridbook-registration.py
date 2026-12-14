import gridbook.plugin as plugin

from vllm.model_executor.layers.quantization import QUANTIZATION_METHODS

plugin.register()
assert "gridbook" in QUANTIZATION_METHODS
assert "prismaquant" in QUANTIZATION_METHODS
