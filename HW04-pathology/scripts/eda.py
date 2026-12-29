"""Exploratory data analysis of the pre-extracted patch features (inspection and plots only)."""
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

from config import cfg
from dataset import load_patch_metadata
from utils import finish

SPLITS = ("train", "test")


def slide_level_table(split: str) -> pd.DataFrame:
    """One row per slide: label, number of patches, number and fraction of tumor patches."""
    slide_name, slide_label, patch_label = load_patch_metadata(split)
    df = pd.DataFrame({"slide_name": slide_name, "slide_label": slide_label, "patch_label": patch_label})
    table = df.groupby("slide_name").agg(
        slide_label=("slide_label", "first"),
        num_patches=("patch_label", "size"),
        num_tumor_patches=("patch_label", "sum"),
    ).reset_index()
    table["tumor_patch_frac"] = table["num_tumor_patches"] / table["num_patches"]
    return table


def dataset_overview() -> pd.DataFrame:
    rows = []
    for split in SPLITS:
        t = slide_level_table(split)
        rows.append({
            "split": split,
            "num_slides": len(t),
            "num_positive_slides": int((t["slide_label"] == 1).sum()),
            "num_negative_slides": int((t["slide_label"] == 0).sum()),
            "total_patches": int(t["num_patches"].sum()),
            "total_tumor_patches": int(t["num_tumor_patches"].sum()),
            "avg_patches_per_slide": round(t["num_patches"].mean(), 1),
        })
    return pd.DataFrame(rows)


def plot_class_balance(save_name="class_balance.png"):
    fig, axes = plt.subplots(1, len(SPLITS), figsize=(5 * len(SPLITS), 4))
    for ax, split in zip(axes, SPLITS):
        counts = slide_level_table(split)["slide_label"].value_counts()
        values = [int(counts.get(0, 0)), int(counts.get(1, 0))]
        ax.bar(["Normal (0)", "Tumor (1)"], values, color=["#4C72B0", "#C44E52"])
        ax.set_title(f"Slide-level class balance: {split}")
        ax.set_ylabel("num slides")
        for i, v in enumerate(values):
            ax.text(i, v, str(v), ha="center", va="bottom")
    fig.tight_layout()
    return finish(fig, save_name)


def plot_bag_size_distribution(save_name="bag_size_distribution.png"):
    fig, ax = plt.subplots(figsize=(7, 4))
    for split in SPLITS:
        ax.hist(slide_level_table(split)["num_patches"], bins=30, alpha=0.6, label=split)
    ax.set_xlabel("patches per slide (bag size)")
    ax.set_ylabel("num slides")
    ax.set_title("Bag-size distribution")
    ax.legend()
    fig.tight_layout()
    return finish(fig, save_name)


def plot_tumor_fraction_distribution(split="train", save_name="tumor_fraction.png"):
    """Tumor regions are small relative to the whole tissue: what makes this hard weakly-supervised MIL."""
    t = slide_level_table(split)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist(t[t["slide_label"] == 1]["tumor_patch_frac"] * 100, bins=20, color="#C44E52")
    ax.set_xlabel("% of a slide's patches labeled tumor")
    ax.set_ylabel("num tumor slides")
    ax.set_title(f"Tumor-patch fraction within positive slides: {split}")
    fig.tight_layout()
    return finish(fig, save_name)


def _sample_features(split: str, n_samples: int = 4000, seed: int = 0):
    """Random subsample of patch feature vectors and their patch labels."""
    patch_label = load_patch_metadata(split)[2]
    idx = np.sort(np.random.default_rng(seed).choice(len(patch_label), size=min(n_samples, len(patch_label)),
                                                     replace=False))
    path = Path(cfg.FEATURE_DIR) / f"{cfg.FILE_PREFIX[split]}_patch_feat.h5"
    with h5py.File(path, "r") as f:
        return f["dataset_1"][idx], patch_label[idx]


def plot_feature_norm_distribution(split="train", save_name="feature_norms.png"):
    feats, labels = _sample_features(split)
    norms = np.linalg.norm(feats, axis=1)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist(norms[labels == 0], bins=40, alpha=0.6, label="normal patch")
    ax.hist(norms[labels == 1], bins=40, alpha=0.6, label="tumor patch")
    ax.set_xlabel(f"L2 norm of {cfg.ENCODER_NAME} feature vector")
    ax.set_ylabel("count")
    ax.set_title(f"Patch-feature norm by label: {split}")
    ax.legend()
    fig.tight_layout()
    return finish(fig, save_name)


def plot_feature_pca(split="train", save_name="feature_pca.png"):
    feats, labels = _sample_features(split)
    proj = PCA(n_components=2, random_state=0).fit_transform(feats)
    fig, ax = plt.subplots(figsize=(6, 5))
    for value, name, color in [(0, "normal", "#4C72B0"), (1, "tumor", "#C44E52")]:
        mask = labels == value
        ax.scatter(proj[mask, 0], proj[mask, 1], s=6, alpha=0.5, color=color, label=name)
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.set_title(f"PCA of patch features (n={len(labels)}): {split}")
    ax.legend()
    fig.tight_layout()
    return finish(fig, save_name)


def run_eda() -> pd.DataFrame:
    """Print the dataset overview and save all EDA figures."""
    overview = dataset_overview()
    print(overview.to_string(index=False))
    plot_class_balance()
    plot_bag_size_distribution()
    plot_tumor_fraction_distribution()
    plot_feature_norm_distribution()
    plot_feature_pca()
    return overview
