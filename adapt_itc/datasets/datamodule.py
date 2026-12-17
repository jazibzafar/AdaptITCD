"""OAM-TCD LightningDataModule: datasets and loaders from the ``data`` config section."""

import lightning as L
from torch.utils.data import DataLoader

from adapt_itc.datasets.dataset import OAMTCDCOCODataset, get_train_transforms
from adapt_itc.io.config import DataCfg
from adapt_itc.utils.misc import collate_fn


class OAMTCDDataModule(L.LightningDataModule):
    def __init__(self, data: DataCfg, data_root: str):
        super().__init__()
        self.data_root = data_root
        self.train_folds = list(data.train_folds)
        self.val_folds = list(data.val_folds)
        self.batch_size = data.batch_size
        self.num_workers = data.num_workers
        self.train_dataset = self.val_dataset = self.test_dataset = None

    def setup(self, stage=None):
        root = self.data_root
        if stage in (None, "fit", "validate") and self.train_dataset is None:
            self.train_dataset = OAMTCDCOCODataset(
                root_dir=root,
                folds=self.train_folds,
                transforms=get_train_transforms(),
                return_masks=True,
            )
            # No augmentation: validation picks the best checkpoint, so it must be deterministic.
            self.val_dataset = OAMTCDCOCODataset(
                root_dir=root,
                folds=self.val_folds,
                transforms=None,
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
