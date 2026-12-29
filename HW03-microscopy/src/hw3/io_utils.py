from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import tifffile


def load_image(path: str | Path) -> np.ndarray:
    image = tifffile.imread(path)
    if image.dtype != np.uint16:
        raise ValueError(f"Expected uint16 TIFF, got {image.dtype}: {path}")
    return image.astype(np.float32) / np.float32(65535.0)


def load_manifest(path: str | Path) -> pd.DataFrame:
    path = Path(path).resolve()
    frame = pd.read_csv(path)
    root = path.parent.parent
    frame["image_path"] = frame.image_path.map(lambda value: root / Path(value))
    frame["reference_path"] = frame.reference_path.map(lambda value: root / Path(value))
    return frame

