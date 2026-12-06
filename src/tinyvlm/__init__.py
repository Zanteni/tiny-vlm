"""TinyVLM: a tiny vision-language model that spells a scene description letter by letter."""

__version__ = "0.2.0"

from .config import TrainConfig, load_config
from .inference import GENERATORS, Generator
from .model import TinyVLM, VLMConfig, build_model

__all__ = [
    "GENERATORS",
    "Generator",
    "TinyVLM",
    "TrainConfig",
    "VLMConfig",
    "__version__",
    "build_model",
    "load_config",
]
