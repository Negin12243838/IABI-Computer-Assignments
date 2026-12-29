"""Shared helpers: seeding, output folders and all plotting functions."""
import os
import random

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import auc, confusion_matrix, roc_curve

from config import cfg


# ---------------------------------------------------------------- seeding & folders
def set_seed(seed: int = cfg.SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def make_output_dirs() -> None:
    for directory in (cfg.CHECKPOINT_DIR, cfg.FIGURE_DIR, cfg.LOG_DIR):
        os.makedirs(directory, exist_ok=True)


# ---------------------------------------------------------------- plotting

def setup_style() -> None:
    try:
        import seaborn as sns
        sns.set_theme(style="whitegrid", context="notebook")
    except ImportError:
        pass
    plt.rcParams["figure.dpi"] = 110
    plt.rcParams["axes.titleweight"] = "bold"


def finish(fig, save_name: str = None):
    """Save the figure under FIGURE_DIR (if named), display it when the backend can, then close it."""
    if save_name:
        os.makedirs(cfg.FIGURE_DIR, exist_ok=True)
        path = os.path.join(cfg.FIGURE_DIR, save_name)
        fig.savefig(path, dpi=150, bbox_inches="tight")
        print(f"[ok] saved {path}")
    if matplotlib.get_backend().lower() != "agg":
        plt.show()
    plt.close(fig)
    return fig


def plot_split_balance(train_ds, val_ds, save_name="train_val_split_balance.png"):
    names = ["train", "val"]
    positives = [sum(ds.get_all_labels()) for ds in (train_ds, val_ds)]
    negatives = [len(ds) - p for ds, p in zip((train_ds, val_ds), positives)]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(names, negatives, label="normal")
    ax.bar(names, positives, bottom=negatives, label="tumor")
    ax.set_ylabel("num slides")
    ax.set_title("Train/val split: class balance")
    ax.legend()
    fig.tight_layout()
    return finish(fig, save_name)


def plot_training_curves(history, save_name="training_curves.png"):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, key, title in [(axes[0], "loss", "Loss"), (axes[1], "acc", "Accuracy")]:
        ax.plot(history["epoch"], history[f"train_{key}"], label="train")
        ax.plot(history["epoch"], history[f"val_{key}"], label="val")
        ax.set_title(title)
        ax.set_xlabel("epoch")
        ax.legend()

    best = history["val_auc"].idxmax()
    axes[2].plot(history["epoch"], history["val_auc"], color="#C44E52")
    axes[2].scatter([history["epoch"][best]], [history["val_auc"][best]], color="black", zorder=5,
                    label=f"best={history['val_auc'][best]:.3f}")
    axes[2].set_title("Val AUC")
    axes[2].set_xlabel("epoch")
    axes[2].legend()
    fig.tight_layout()
    return finish(fig, save_name)


def plot_confusion_matrix(labels, preds, class_names=("normal", "tumor"), save_name="confusion_matrix.png"):
    cm = confusion_matrix(labels, preds, labels=[0, 1])
    fig, ax = plt.subplots(figsize=(4.5, 4))
    image = ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1], class_names)
    ax.set_yticks([0, 1], class_names)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_title("Confusion matrix: test split")
    fig.colorbar(image, fraction=0.046, pad=0.04)
    fig.tight_layout()
    return finish(fig, save_name)


def plot_roc_curve(labels, probs, save_name="roc_curve.png"):
    fpr, tpr, _ = roc_curve(labels, probs)
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot(fpr, tpr, color="#C44E52", label=f"AUC = {auc(fpr, tpr):.3f}")
    ax.plot([0, 1], [0, 1], "--", color="gray", label="chance")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC curve: test split")
    ax.legend()
    fig.tight_layout()
    return finish(fig, save_name)


_STRATEGY_STYLE = {
    "attention_topk": {"color": "#4C72B0", "label": "attention top-k (highest attention)"},
    "random": {"color": "#55A868", "label": "random (mean of seeds)"},
}


def plot_ablation(df, save_name="topk_ablation.png"):
    """Left: AUC vs patch budget (random with +-1 std band). Right: time per slide vs patch budget."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    for strategy in df["strategy"].unique():
        sub = df[df["strategy"] == strategy].sort_values("avg_patches")
        style = _STRATEGY_STYLE.get(strategy, {"color": None, "label": strategy})
        axes[0].plot(sub["avg_patches"], sub["AUC"], marker="o", **style)
        if strategy == "random":
            axes[0].fill_between(sub["avg_patches"], sub["AUC"] - sub["AUC_std"], sub["AUC"] + sub["AUC_std"],
                                 color=style["color"], alpha=0.2)
        axes[1].plot(sub["avg_patches"], sub["avg_time_ms"], marker="o", **style)

    for ax in axes:
        ax.set_xscale("log")
        ax.set_xlabel("avg. patches processed per slide (log scale)")
        ax.legend()
    axes[0].axhline(0.5, ls="--", color="gray", lw=0.8)
    axes[0].set_ylabel("AUC")
    axes[0].set_title("Performance vs. patch budget")
    axes[1].set_ylabel("avg. time per slide (ms)")
    axes[1].set_title("Compute cost vs. patch budget")
    fig.tight_layout()
    return finish(fig, save_name)


def plot_ablation_at_k(df, k: int, save_name: str = None):
    """Bar chart of AUC per strategy at a fixed patch budget k."""
    sub = df[df["k"] == k].set_index("strategy")
    order = [s for s in _STRATEGY_STYLE if s in sub.index]
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.bar(order, sub.loc[order, "AUC"], yerr=sub.loc[order, "AUC_std"], capsize=4,
           color=[_STRATEGY_STYLE[s]["color"] for s in order])
    ax.axhline(0.5, ls="--", color="gray", lw=0.8)
    ax.set_ylim(0, 1)
    ax.set_ylabel("AUC")
    ax.set_title(f"AUC at k={k} patches/slide")
    for i, s in enumerate(order):
        ax.text(i, sub.loc[s, "AUC"] + 0.02, f"{sub.loc[s, 'AUC']:.3f}", ha="center")
    fig.tight_layout()
    return finish(fig, save_name or f"ablation_k{k}_comparison.png")
