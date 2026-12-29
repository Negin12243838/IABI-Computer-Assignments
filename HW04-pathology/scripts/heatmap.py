"""Attention heatmaps from per-patch coordinates (test split only).

The FocusMIL coordinate file stores, per slide, `coords` (N, 2) and `feat` (N, D). Its patch
order is not guaranteed to match the feature file that patch_label follows, so
get_aligned_coords() verifies the order from the features themselves and re-aligns if needed.

Each figure has three panels: ground-truth tumor, log relative attention (0 = uniform),
and the top-k attended patches against the ground truth.
"""

import h5py
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import TwoSlopeNorm
from matplotlib.lines import Line2D

from attention import raw_attention, relative_attention
from config import cfg
from dataset import Camelyon16BagDataset, load_patch_metadata
from utils import finish


class HeatmapData:
    """Test-split bags + coordinates + patch labels, aligned to the feature-file row order."""

    def __init__(self):
        self.dataset = Camelyon16BagDataset("test")
        self.coords_file = h5py.File(cfg.COORDS_H5, "r")
        self.patch_label = load_patch_metadata("test")[2]

    def get_aligned_coords(self, slide_id: str):
        """Return (coords in dataset row order, mode). mode is "identity", "reordered" or a
        failure reason, in which case coords is None."""
        rows = self.dataset.slide_to_rows[slide_id]
        feats_ds = self.dataset.h5["dataset_1"][rows].astype(np.float32)
        group = self.coords_file[slide_id]
        feats_cf, coords = group["feat"][:].astype(np.float32), group["coords"][:]

        if feats_ds.shape != feats_cf.shape:
            return None, f"count mismatch {feats_ds.shape[0]} vs {feats_cf.shape[0]}"
        if np.allclose(feats_ds, feats_cf, atol=1e-4):
            return coords, "identity"

        lookup = {row.tobytes(): i for i, row in enumerate(feats_cf)}
        try:
            perm = np.array([lookup[row.tobytes()] for row in feats_ds])
        except KeyError:
            return None, "features differ (cannot match rows)"
        if len(set(perm.tolist())) != len(perm):
            return None, "duplicate feature rows (ambiguous)"
        return coords[perm], "reordered"

    def check_alignment(self) -> dict:
        """Group slide ids by alignment mode; call once before plotting."""
        modes = {}
        for slide_id in self.dataset.slide_ids:
            modes.setdefault(self.get_aligned_coords(slide_id)[1], []).append(slide_id)
        for mode, slides in modes.items():
            print(f"  {mode:40s}: {len(slides)} slides")
        return modes


def _grid_index(coords: np.ndarray):
    """Map level-0 coordinates to integer grid cells using the stride inferred from the data."""
    def stride(values):
        diffs = np.diff(np.unique(values))
        return diffs[diffs > 0].min()
    xs, ys = coords[:, 0], coords[:, 1]
    return ((xs - xs.min()) // stride(xs)).astype(int), ((ys - ys.min()) // stride(ys)).astype(int)


def plot_attention_heatmap(model, data: HeatmapData, slide_id: str, k: int = None, save_name: str = None):
    k = k or cfg.HEATMAP_TOPK
    coords, mode = data.get_aligned_coords(slide_id)
    if coords is None:
        print(f"[skip] {slide_id}: {mode}")
        return None

    features, _, _ = data.dataset.get_by_id(slide_id)
    y = data.patch_label[data.dataset.slide_to_rows[slide_id]]
    A = raw_attention(model, features)
    ix, iy = _grid_index(coords)

    def to_grid(values):
        grid = np.full((iy.max() + 1, ix.max() + 1), np.nan)
        grid[iy, ix] = values
        return grid

    tissue = to_grid(np.ones(len(y)))
    tumor = y == 1
    in_topk = np.zeros(len(y), dtype=bool)
    in_topk[np.argsort(-A)[:k]] = True
    hits, wrong, missed = in_topk & tumor, in_topk & ~tumor, tumor & ~in_topk

    fig, axes = plt.subplots(1, 3, figsize=(17, 6))
    for ax in (axes[0], axes[2]):
        ax.imshow(tissue, cmap="Greys", vmin=0, vmax=3, interpolation="nearest")

    axes[0].scatter(ix[tumor], iy[tumor], s=14, c="red", marker="s", linewidths=0)
    axes[0].set_title(f"{slide_id}: tumor patches {int(tumor.sum())}/{len(y)}")

    log_attention = np.log10(np.clip(relative_attention(A), 1e-2, None))
    image = axes[1].imshow(to_grid(log_attention), cmap="BrBG", norm=TwoSlopeNorm(0, -1.5, 1.5),
                           interpolation="nearest")
    fig.colorbar(image, ax=axes[1], fraction=0.04, pad=0.02).set_label("log10 relative attention (0 = uniform)")
    axes[1].set_title("attention  log10(softmax(A_raw)*N)")

    axes[2].scatter(ix[missed], iy[missed], s=14, c="red", marker="s", linewidths=0)
    axes[2].scatter(ix[wrong], iy[wrong], s=22, c="royalblue", marker="o", linewidths=0)
    axes[2].scatter(ix[hits], iy[hits], s=30, c="limegreen", marker="o", edgecolors="black", linewidths=0.5)
    axes[2].set_title(f"top-{k} attended: precision@{k} = {y[in_topk].mean():.2f} ({int(hits.sum())} hits)")
    axes[2].legend(handles=[
        Line2D([], [], marker="o", ls="", color="limegreen", mec="black", label="top-k & tumor (hit)"),
        Line2D([], [], marker="o", ls="", color="royalblue", label="top-k & normal"),
        Line2D([], [], marker="s", ls="", color="red", label="tumor not in top-k"),
    ], loc="lower right", fontsize=8)

    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])
    fig.tight_layout()
    return finish(fig, save_name)


def select_heatmap_slides(per_slide) -> dict:
    """Pick illustrative tumor slides: worst / median / best patch-AUC among slides with
    enough tumor patches (micro-metastases make AUC meaningless), plus the largest tumor."""
    big = per_slide[per_slide["n_tumor"] >= cfg.HEATMAP_MIN_TUMOR_PATCHES].sort_values("auc")
    big = big.reset_index(drop=True)
    print(f"{len(big)} of {len(per_slide)} tumor slides have >= {cfg.HEATMAP_MIN_TUMOR_PATCHES} tumor patches")
    return {
        "worst": big.iloc[0]["slide"],
        "median": big.iloc[len(big) // 2]["slide"],
        "best": big.iloc[-1]["slide"],
        "largest": per_slide.sort_values("n_tumor").iloc[-1]["slide"],
    }


def generate_heatmaps(model, per_slide) -> dict:
    data = HeatmapData()
    print("coordinate alignment:")
    data.check_alignment()
    slides = select_heatmap_slides(per_slide)
    table = per_slide.set_index("slide")
    for tag, slide_id in slides.items():
        row = table.loc[slide_id]
        print(f"{tag:8s} {slide_id}  n_tumor={int(row['n_tumor'])}  "
              f"AUC={row['auc']:.3f}  p@{cfg.HEATMAP_TOPK}={row.get(f'p@{cfg.HEATMAP_TOPK}', float('nan')):.2f}")
        plot_attention_heatmap(model, data, slide_id, save_name=f"heatmap_{tag}_{slide_id}.png")
    return slides
