"""Slide-level evaluation on the official CAMELYON16 test split.

Metrics: AUC, accuracy, F1, sensitivity, specificity.
"""
import os

import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, roc_auc_score
from torch.utils.data import DataLoader

from config import cfg
from dataset import Camelyon16BagDataset, bag_collate_fn
from model import CLAM_SB


def load_best_model(device=cfg.DEVICE) -> CLAM_SB:
    """Load the best checkpoint (cfg.CHECKPOINT_DIR / cfg.CHECKPOINT_NAME) in eval mode."""
    path = os.path.join(cfg.CHECKPOINT_DIR, cfg.CHECKPOINT_NAME)
    model = CLAM_SB().to(device)
    # map_location: a checkpoint saved on a GPU also loads on a CPU-only machine
    model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    return model.eval()


@torch.no_grad()
def get_predictions(model, device=cfg.DEVICE):
    """Run the model on every test slide (full bag, no instance loss).

    Returns three plain lists: labels, probs (probability of tumor), preds (hard class).
    """
    model.eval()
    loader = DataLoader(Camelyon16BagDataset("test"), batch_size=1, shuffle=False, collate_fn=bag_collate_fn)
    labels, probs, preds = [], [], []
    for features, label, _ in loader:
        results = model(features.to(device), label=None, instance_eval=False)
        labels.append(int(label))
        probs.append(results["Y_prob"][0, 1].item())
        preds.append(int(results["Y_hat"]))
    return labels, probs, preds


def compute_metrics(labels, probs, preds) -> dict:
    """Return a dict with the keys AUC, Accuracy, F1, Sensitivity, Specificity."""
    tn, fp, fn, tp = confusion_matrix(labels, preds, labels=[0, 1]).ravel()
    return {
        "AUC": roc_auc_score(labels, probs) if len(set(labels)) > 1 else float("nan"),   # needs both classes
        "Accuracy": accuracy_score(labels, preds),
        "F1": f1_score(labels, preds, zero_division=0),
        "Sensitivity": tp / (tp + fn) if tp + fn else 0.0,      # recall on tumor slides
        "Specificity": tn / (tn + fp) if tn + fp else 0.0,      # recall on normal slides
    }


def evaluate_test_set(model, device=cfg.DEVICE) -> dict:
    return compute_metrics(*get_predictions(model, device))
