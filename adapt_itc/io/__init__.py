"""All config and run IO. See docs/io_config_redesign.md."""

from adapt_itc.io.config import (
    Config,
    ConfigError,
    build_config,
    config_from_dict,
    has_grid,
    load_config,
    load_paths,
    load_sweep,
    to_dict,
)
from adapt_itc.io.rundir import RunDir
from adapt_itc.io.yaml import dump_yaml, load_yaml

__all__ = [
    "Config",
    "ConfigError",
    "RunDir",
    "build_config",
    "config_from_dict",
    "dump_yaml",
    "has_grid",
    "load_config",
    "load_model",
    "load_paths",
    "load_sweep",
    "load_yaml",
    "save_model",
    "to_dict",
]


def __getattr__(name):
    # model_io imports torch and the model code (which imports io.config): load it on first use,
    # so importing a config stays cheap and free of import cycles.
    if name in ("save_model", "load_model"):
        from adapt_itc.io import model_io

        return getattr(model_io, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
