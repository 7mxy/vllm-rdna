"""Opt-in vLLM production extension for the qualified exact K160 dense2D path."""
import os

__version__="0.1.0rc1"
PLUGIN_NAME="k160_dense2d"
ENABLE_FLAG="DSV4_K160_DENSE2D"


def register():
    """Native vllm.general_plugins entry point; disabled means no installation."""
    if os.environ.get(ENABLE_FLAG)!="1":
        return
    from .config import verify_assets
    from .runtime import install
    verify_assets()
    install()
