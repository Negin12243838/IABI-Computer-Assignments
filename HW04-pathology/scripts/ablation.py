"""Patch-budget ablation on the test split.

Question: can we match full-bag performance with only a few patches per slide?
Strategies: attention_topk (k highest-attention patches) and random (mean over seeds).

run_ablation returns a DataFrame with one row per (strategy, k) and exactly these columns:
    strategy, k, AUC, Accuracy, F1, Sensitivity, Specificity, avg_patches, avg_time_ms, AUC_std
  k            the budget, or the string "all" when k is None
  avg_patches  mean number of patches actually processed per slide
  avg_time_ms  mean time per slide in ms (score_time + agg_time)
  AUC_std      std of the AUC over the variants of a strategy (ddof=0); 0 for attention_topk
The plotting code in utils.py reads these names.

"""
from functools import partial

import numpy as np
import pandas as pd

from config import cfg
from dataset import Camelyon16BagDataset
from evaluate import compute_metrics
from patch_selection import attention_guided_topk, random_topk

_METRIC_KEYS = ["AUC", "Accuracy", "F1", "Sensitivity", "Specificity"]


def _strategies(n_random_seeds: int) -> dict:
    """name -> list of selection functions (random has one per seed)."""
    return {
        "attention_topk": [attention_guided_topk],
        "random": [partial(random_topk, seed=seed) for seed in range(n_random_seeds)],
    }


def _summarize(records: dict) -> dict:
    """Metrics + avg_patches + avg_time_ms for ONE strategy variant.

    records has per-slide lists: labels, probs, preds, n_patches, times (seconds).
    """
    return {
        **compute_metrics(records["labels"], records["probs"], records["preds"]),
        "avg_patches": float(np.mean(records["n_patches"])),
        "avg_time_ms": 1000 * float(np.mean(records["times"])),
    }


def run_ablation(model, k_values=None, n_random_seeds: int = None, device=cfg.DEVICE) -> pd.DataFrame:
    k_values = k_values or cfg.TOPK_EVAL_LIST
    n_random_seeds = n_random_seeds or cfg.N_RANDOM_SEEDS
    model.eval()
    dataset = Camelyon16BagDataset("test")
    strategies = _strategies(n_random_seeds)
    rows = []

    for k in k_values:
        # one record (per-slide lists) for every variant of every strategy
        records = {name: [{"labels": [], "probs": [], "preds": [], "n_patches": [], "times": []}
                          for _ in variants] for name, variants in strategies.items()}
        for slide_id in dataset.slide_ids:
            features, label, _ = dataset.get_by_id(slide_id)     # loaded once: same bag for every variant
            features = features.to(device)
            for name, variants in strategies.items():
                for select, rec in zip(variants, records[name]):
                    results, info = select(model, features, k, device)
                    rec["labels"].append(int(label))
                    rec["probs"].append(results["Y_prob"][0, 1].item())
                    rec["preds"].append(int(results["Y_hat"]))
                    rec["n_patches"].append(info["n_patches"])
                    rec["times"].append(info["score_time"] + info["agg_time"])

        for name in strategies:
            variants = pd.DataFrame([_summarize(rec) for rec in records[name]])
            rows.append({"strategy": name, "k": "all" if k is None else k,
                         **variants.mean().to_dict(), "AUC_std": variants["AUC"].std(ddof=0)})
        print(f"k={rows[-1]['k']!s:>4}: " + " | ".join(
            f"{r['strategy']} AUC={r['AUC']:.4f}" for r in rows[-len(strategies):]))

    return pd.DataFrame(rows, columns=["strategy", "k", *_METRIC_KEYS, "avg_patches", "avg_time_ms", "AUC_std"])
