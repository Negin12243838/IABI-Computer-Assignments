"""Data layer: bridge between the pre-extracted features and the MIL model, plus the train/val split.

Each whole-slide image (WSI) is one bag of shape (num_patches, FEATURE_DIM).
Storage: one big .h5 file per split (all patches of all slides concatenated) plus
parallel .npy arrays telling which slide each row belongs to. Row indices are grouped
per slide once; the h5 file is then sliced lazily per bag, so it is never loaded whole.
"""
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset

from config import cfg


def load_patch_metadata(split: str):
    """Return (slide_name, slide_label, patch_label) arrays, one entry per patch row.

    split: "train" or "test" (mapped to FocusMIL's "train" / "val" file prefixes).
    patch_label is binarised: 1 = tumor patch.
    """
    prefix = cfg.FILE_PREFIX[split]
    feature_dir = Path(cfg.FEATURE_DIR)
    slide_name = np.load(feature_dir / f"{prefix}_patch_corresponding_slide_name.npy", allow_pickle=True)
    slide_label = np.load(feature_dir / f"{prefix}_patch_corresponding_slide_label.npy", allow_pickle=True)
    patch_label = np.load(feature_dir / f"{prefix}_patch_label.npy", allow_pickle=True)
    return slide_name, slide_label, (np.asarray(patch_label) > 0).astype(int)


class Camelyon16BagDataset(Dataset):
    """One item = one slide: (features [N, D], slide label, slide id)."""

    def __init__(self, split: str = "train", slide_subset: list = None):
        assert split in cfg.FILE_PREFIX, f"split must be one of {list(cfg.FILE_PREFIX)}"
        self.split = split
        self.h5_path = Path(cfg.FEATURE_DIR) / f"{cfg.FILE_PREFIX[split]}_patch_feat.h5"
        self._h5 = None   # opened lazily (safe with DataLoader workers)

        slide_name, slide_label, _ = load_patch_metadata(split)
        table = pd.DataFrame({"slide_name": slide_name, "row": np.arange(len(slide_name)),
                              "slide_label": slide_label})
        # Rows are ascending per slide, as required by h5py fancy indexing.
        self.slide_to_rows = table.groupby("slide_name")["row"].apply(lambda s: s.to_numpy())
        self.slide_to_label = table.groupby("slide_name")["slide_label"].first()
        self.slide_ids = slide_subset if slide_subset is not None else sorted(self.slide_to_rows.index)

    def __len__(self):
        return len(self.slide_ids)

    @property
    def h5(self):
        if self._h5 is None:
            self._h5 = h5py.File(self.h5_path, "r")
        return self._h5

    def get_by_id(self, slide_id: str):
        rows = self.slide_to_rows[slide_id]
        features = torch.from_numpy(self.h5["dataset_1"][rows]).float()
        label = torch.tensor(int(self.slide_to_label[slide_id]), dtype=torch.long)
        return features, label, slide_id

    def __getitem__(self, idx):
        return self.get_by_id(self.slide_ids[idx])

    def get_all_labels(self) -> list:
        """Slide-level labels of the slides in this dataset (used for stratified splitting)."""
        return [int(self.slide_to_label[sid]) for sid in self.slide_ids]


def bag_collate_fn(batch):
    """CLAM trains with batch_size=1 because bags have variable size."""
    assert len(batch) == 1, "MIL bags are processed one slide at a time"
    return batch[0]


# ---------------------------------------------------------------- train / validation split
# The validation set is carved out of the official CAMELYON16 *train* slides (by slide,
# stratified on the slide label), so the official test split stays untouched until the
# final evaluation.

def make_train_val_datasets(verbose: bool = True):
    full_train = Camelyon16BagDataset(split="train")
    train_ids, val_ids = train_test_split(
        full_train.slide_ids,
        test_size=cfg.VAL_FRACTION,
        stratify=full_train.get_all_labels(),
        random_state=cfg.SEED,
    )
    train_ds = Camelyon16BagDataset("train", slide_subset=train_ids)
    val_ds = Camelyon16BagDataset("train", slide_subset=val_ids)
    if verbose:
        print(f"[ok] train: {len(train_ds)} slides | val: {len(val_ds)} slides")
    return train_ds, val_ds
