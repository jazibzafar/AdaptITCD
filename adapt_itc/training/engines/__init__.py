from adapt_itc.training.engines.base import BaseEngine
from adapt_itc.training.engines.instance_seg import InstanceSegEngine

# task (from the architecture's config class) -> engine class
ENGINES = {
    "instance_seg": InstanceSegEngine,
}

__all__ = ["ENGINES", "BaseEngine", "InstanceSegEngine"]
