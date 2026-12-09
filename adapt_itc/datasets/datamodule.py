"""OAM-TCD LightningDataModule: datasets and loaders from the ``data`` config section."""

import lightning as L
from torch.utils.data import DataLoader

from adapt_itc.datasets.dataset import OAMTCDCOCODataset, get_train_transforms
from adapt_itc.utils.misc import collate_fn


class OAMTCDDataModule(L.LightningDataModule):
    def __init__(self, data_cfg):
        super().__init__()
        self.cfg = data_cfg
        split = data_cfg["splits"][data_cfg["split"]]
        self.train_folds = list(split["train"])
        self.val_folds = list(split["val"])
        self.batch_size = data_cfg["batch_size"]
        self.num_workers = data_cfg["num_workers"]
        self.train_dataset = self.val_dataset = self.test_dataset = None

    def setup(self, stage=None):
        root = self.cfg["root"]
        if stage in (None, "fit", "validate") and self.train_dataset is None:
            self.train_dataset = OAMTCDCOCODataset(
                root_dir=root,
                folds=self.train_folds,
                transforms=get_train_transforms(),
                return_masks=True,
            )
            # PARITY: validation still uses the training augmentations, as the old script did.
            self.val_dataset = OAMTCDCOCODataset(
                root_dir=root,
                folds=self.val_folds,
                transforms=get_train_transforms(),
                return_masks=True,
            )
        if stage in (None, "test") and self.test_dataset is None:
            self.test_dataset = OAMTCDCOCODataset(
                root_dir=root, split="test", folds=None, return_masks=True
            )

    def train_dataloader(self):
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            num_workers=self.num_workers,
            pin_memory=True,
            persistent_workers=self.num_workers > 0,
            shuffle=True,
            drop_last=True,
            collate_fn=collate_fn,
        )

    def val_dataloader(self):
        return DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            num_workers=self.num_workers,
            pin_memory=True,
            persistent_workers=False,
            drop_last=False,
            collate_fn=collate_fn,
        )

    def test_dataloader(self):
        return DataLoader(
            self.test_dataset,
            batch_size=self.batch_size,
            num_workers=self.num_workers,
            pin_memory=True,
            persistent_workers=False,
            drop_last=False,
            collate_fn=collate_fn,
        )
