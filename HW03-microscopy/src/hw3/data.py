from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from imageio.v3 import imread
from torch.utils.data import Dataset


def load_manifest(path: str | Path) -> pd.DataFrame:
    """Load the supplied raw/reference manifest and resolve image paths."""
    path = Path(path).resolve()
    frame = pd.read_csv(path)
    required = {"sample_id", "split", "microscope", "fov", "capture", "raw_path", "reference_path"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Manifest is missing columns: {sorted(missing)}")
    root = path.parent.parent
    frame["raw_path"] = frame.raw_path.map(lambda value: root / value)
    frame["reference_path"] = frame.reference_path.map(lambda value: root / value)
    return frame


def read_grayscale(path: str | Path) -> np.ndarray:
    image = np.asarray(imread(path))
    if image.ndim == 3:
        image = image[..., 0]
    if image.ndim != 2:
        raise ValueError(f"Expected a 2D image, got {image.shape}: {path}")
    return image


def percentile_normalize(image: np.ndarray, low: float, high: float) -> np.ndarray:
    """Apply supplied affine scaling parameters and return float32 without clipping."""
    image = np.asarray(image, dtype=np.float32)
    if not high > low:
        raise ValueError("Normalization percentiles have zero range")
    return ((image - np.float32(low)) / np.float32(high - low)).astype(np.float32)


def fit_normalization(training: pd.DataFrame, percentiles=(1.0, 99.8)) -> dict:
    """Fit one shared raw/reference transform per microscope from training data."""
    if len(training) == 0:
        raise ValueError("Cannot fit normalization from an empty training split")
    if "split" in training and set(training.split) != {"train"}:
        raise ValueError("Normalization may only be fitted from training rows")
    fitted: dict[str, dict[str, float]] = {}
    for microscope, group in training.groupby("microscope", sort=True):
        paths = list(group.raw_path)
        paths.extend(sorted(set(group.reference_path), key=str))
        pixels = np.concatenate([read_grayscale(path).reshape(-1) for path in paths])
        lower, upper = np.percentile(pixels, percentiles)
        if not upper > lower:
            raise ValueError(f"Normalization range is zero for {microscope}")
        fitted[str(microscope)] = {"lower": float(lower), "upper": float(upper)}
    return {
        "policy": "training_split_per_microscope_shared_affine",
        "percentiles": [float(percentiles[0]), float(percentiles[1])],
        "sources": "all_training_raw_images_and_unique_training_references",
        "clip_during_training": False,
        "clip_for_storage_and_metrics": True,
        "microscopes": fitted,
    }


def save_normalization(normalization: dict, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(normalization, indent=2), encoding="utf-8")


def load_normalization(path: str | Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_pair(row: pd.Series, normalization: dict) -> tuple[np.ndarray, np.ndarray]:
    raw = read_grayscale(row.raw_path)
    reference = read_grayscale(row.reference_path)
    if raw.shape != reference.shape:
        raise ValueError(f"Shape mismatch for {row.sample_id}: {raw.shape} and {reference.shape}")
    parameters = normalization["microscopes"][str(row.microscope)]
    return (
        percentile_normalize(raw, parameters["lower"], parameters["upper"]),
        percentile_normalize(reference, parameters["lower"], parameters["upper"]),
    )


class RandomPatchDataset(Dataset):
    """Aligned random patches sampled from normalized full-image pairs."""

    def __init__(self, manifest: pd.DataFrame, normalization: dict, patch_size: int, length: int, seed: int, augment: bool):
        self.rows = [row for _, row in manifest.iterrows()]
        self.pairs = [load_pair(row, normalization) for row in self.rows]
        self.patch_size = int(patch_size)
        self.length = int(length)
        self.seed = int(seed)
        self.augment = bool(augment)
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, index: int):
        """Return a deterministic aligned `(1,H,W)` raw/reference patch pair.

        Why a per-sample generator: a DataLoader may visit indices in any
        order, so we build the RNG from (seed, epoch, index). The same index in
        the same epoch always gives the same patch (reproducible), but every
        epoch sees new crops (more diversity than a fixed crop set).
        """
        rng = np.random.default_rng([self.seed, self.epoch, int(index)])

        # 1) pick one aligned image pair (raw frame + its 50-frame reference)
        pair_index = int(rng.integers(len(self.pairs)))
        raw, reference = self.pairs[pair_index]

        # 2) sample a crop that fits completely inside the image
        height, width = raw.shape
        size = self.patch_size
        if height < size or width < size:
            raise ValueError(
                f"Patch size {size} is larger than image {height}x{width} "
                f"(pair index {pair_index})"
            )
        top = int(rng.integers(0, height - size + 1))
        left = int(rng.integers(0, width - size + 1))
        raw_patch = raw[top:top + size, left:left + size]
        target_patch = reference[top:top + size, left:left + size]

        # 3) augmentation: the SAME rotation/flip must hit input and target,
        #    otherwise the network learns to map a rotated input to an
        #    unrotated target and the supervision is wrong.
        if self.augment:
            turns = int(rng.integers(4))           # 0, 90, 180, 270 degrees
            raw_patch = np.rot90(raw_patch, turns)
            target_patch = np.rot90(target_patch, turns)
            if rng.integers(2):                    # horizontal flip with p=0.5
                raw_patch = np.fliplr(raw_patch)
                target_patch = np.fliplr(target_patch)

        # 4) convert to contiguous float32 tensors with a channel axis (1,H,W)
        raw_tensor = torch.from_numpy(np.ascontiguousarray(raw_patch, dtype=np.float32))[None]
        target_tensor = torch.from_numpy(np.ascontiguousarray(target_patch, dtype=np.float32))[None]
        return raw_tensor, target_tensor
