"""Facts about the OAM-TCD dataset. Not configuration: they describe the data, not an experiment.

Kept free of heavy imports so the config loader can validate folds without importing torch.
"""

# Label ids. The ``categories`` names in the COCO JSONs are swapped and wrong; these are right.
LABELS = {1: "treegroup", 2: "singletree"}
# + background (0), as torchvision detection models expect
NUM_CLASSES = len(LABELS) + 1

# Training annotations come as coco_annotations_fold_{0..NUM_FOLDS-1}.json.
NUM_FOLDS = 5
