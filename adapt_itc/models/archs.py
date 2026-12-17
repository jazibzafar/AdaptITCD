"""Architecture table: ``model.arch`` -> builder.

Each architecture's config section is in ``adapt_itc.io.config.ARCH_CONFIGS`` (same keys; the config
class also names the task, which selects the engine). Adding an architecture = one config
dataclass there, one builder, one entry here.

A builder is ``build(model_cfg, num_classes, weights_file) -> (model, BackboneSpec)``.
"""

from adapt_itc.models.integrations.torchvision.mask_rcnn import build_mask_rcnn

ARCHS = {"maskrcnn": build_mask_rcnn}
