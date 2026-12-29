"""Download and verify the pre-extracted FocusMIL features.

FocusMIL already ran the first pipeline stages offline
(WSI -> tissue detection -> patch extraction -> CTransPath encoder),
so this module only fetches and checks their outputs.
"""
import hashlib
import os
from pathlib import Path

import h5py
import numpy as np
from huggingface_hub import hf_hub_download, login, snapshot_download

from config import cfg

_SPLIT_FILES = ("patch_feat.h5", "patch_label.npy", "patch_corresponding_slide_name.npy",
                "patch_corresponding_slide_label.npy")


def login_if_token() -> None:
    """Authenticate when HF_TOKEN is set (the dataset is public; this only lifts rate limits)."""
    token = os.environ.get("HF_TOKEN")
    if token:
        login(token=token)


def required_files() -> list:
    feature_files = [Path(cfg.FEATURE_DIR) / f"{prefix}_{name}"
                     for prefix in cfg.FILE_PREFIX.values() for name in _SPLIT_FILES]
    return feature_files + [Path(cfg.COORDS_H5)]


def data_present() -> bool:
    return all(path.exists() for path in required_files())


def download_data() -> None:
    """Download the CTransPath features (~8 GB) and the test-split coordinates (~2.8 GB)."""
    Path(cfg.DATA_ROOT).mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id=cfg.HF_REPO, repo_type="dataset", local_dir=cfg.DATA_ROOT,
        allow_patterns=[f"{cfg.ENCODER_FOLDER}/*", "MANIFEST.sha256"],
    )
    hf_hub_download(cfg.HF_REPO, cfg.COORDS_REL_PATH, repo_type="dataset", local_dir=cfg.DATA_ROOT)
    print(f"[ok] {cfg.ENCODER_NAME} features and coordinates are in {cfg.DATA_ROOT}")


def _sha256(path: Path, chunk: int = 1 << 24) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_checksums() -> None:
    """Check every locally present file against MANIFEST.sha256."""
    manifest = Path(cfg.DATA_ROOT) / "MANIFEST.sha256"
    if not manifest.exists():
        print("[warn] MANIFEST.sha256 not found, skipping checksum verification.")
        return
    failures, checked = [], 0
    for line in manifest.read_text().splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        expected, _, rel_path = line.strip().split(None, 2)
        path = Path(cfg.DATA_ROOT) / rel_path
        if path.exists():
            checked += 1
            if _sha256(path) != expected:
                failures.append(rel_path)
    if failures:
        raise RuntimeError(f"Checksum mismatch: {failures}")
    print(f"[ok] verified {checked} files against the manifest")


def check_feature_files() -> None:
    """Assert feature dimension and row counts are consistent for every split."""
    for split, prefix in cfg.FILE_PREFIX.items():
        with h5py.File(Path(cfg.FEATURE_DIR) / f"{prefix}_patch_feat.h5", "r") as f:
            n_rows, dim = f["dataset_1"].shape
        names = np.load(Path(cfg.FEATURE_DIR) / f"{prefix}_patch_corresponding_slide_name.npy", allow_pickle=True)
        assert dim == cfg.FEATURE_DIM, f"{split}: feature dim {dim} != {cfg.FEATURE_DIM}"
        assert n_rows == len(names), f"{split}: {n_rows} feature rows != {len(names)} metadata rows"
        print(f"[ok] {split}: {n_rows} patches x {dim} dims")
