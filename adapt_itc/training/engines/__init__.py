from adapt_itc.training.engines.base import BaseEngine
from adapt_itc.training.engines.instance_seg import InstanceSegEngine

# config key `task` -> engine class
ENGINES = {
    "instance_seg": InstanceSegEngine,
}


def get_engine_cls(task: str):
    if task not in ENGINES:
        raise KeyError(f"No engine for task {task!r}; available: {list(ENGINES)}")
    return ENGINES[task]


__all__ = ["BaseEngine", "InstanceSegEngine", "ENGINES", "get_engine_cls"]
