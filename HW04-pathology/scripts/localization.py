"""Localization: does the attention find the tumor patches? (interpretability check)

For every test slide that has BOTH tumor and normal patches, compare the raw attention of the
patches with the ground-truth patch labels: patch-level AUC and precision@k. Attention is
normalised within a slide, so compute the metrics per slide and then average them.

Helpers you can use: raw_attention (attention.py), load_patch_metadata and
Camelyon16BagDataset (dataset.py: slide_ids, slide_to_rows, get_by_id).

localization_eval returns (per_slide DataFrame, summary Series).
  per_slide columns: slide, n_patches, n_tumor, tumor_frac, auc, p@<k> for every k in ks
  summary index:     n_tumor_slides_evaluated, mean_slide_AUC, median_slide_AUC,
                     random_baseline_precision (mean tumor_frac), mean_precision@<k> for every k
heatmap.py reads these names.

"""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from attention import raw_attention
from config import cfg
from dataset import Camelyon16BagDataset, load_patch_metadata


def localization_eval(model, ks=None, device=cfg.DEVICE):
    """Return (per-slide DataFrame, summary Series) on the test split."""
    ks = ks or cfg.LOCALIZATION_KS
    dataset = Camelyon16BagDataset("test")
    _, _, patch_label = load_patch_metadata("test")

    rows = []
    for slide_id in dataset.slide_ids:
        y = patch_label[dataset.slide_to_rows[slide_id]]
        if y.min() == y.max():              # needs both tumor and normal patches
            continue
        A = raw_attention(model, dataset.get_by_id(slide_id)[0], device)
        ranked = y[np.argsort(-A)]          # patch labels, most attended first
        rows.append({"slide": slide_id, "n_patches": len(y), "n_tumor": int(y.sum()),
                     "tumor_frac": y.mean(), "auc": roc_auc_score(y, A),
                     **{f"p@{k}": ranked[:k].mean() for k in ks}})

    per_slide = pd.DataFrame(rows, columns=["slide", "n_patches", "n_tumor", "tumor_frac", "auc",
                                            *(f"p@{k}" for k in ks)])
    summary = pd.Series({
        "n_tumor_slides_evaluated": len(per_slide),
        "mean_slide_AUC": per_slide["auc"].mean(),
        "median_slide_AUC": per_slide["auc"].median(),
        "random_baseline_precision": per_slide["tumor_frac"].mean(),    # precision of a random ranking
        **{f"mean_precision@{k}": per_slide[f"p@{k}"].mean() for k in ks},
    }, name="value")
    return per_slide, summary
