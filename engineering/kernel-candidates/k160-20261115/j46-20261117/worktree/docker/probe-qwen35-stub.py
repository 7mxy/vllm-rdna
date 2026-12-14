import torchvision

print("torchvision stub", torchvision.__version__)

from torchvision.transforms.v2 import functional as tvF
from vllm.model_executor.models.qwen3_5 import Qwen3_5ForConditionalGeneration

print("torchvision v2 stub", tvF.__name__)
print("qwen35 conditional import ok", Qwen3_5ForConditionalGeneration.__name__)
