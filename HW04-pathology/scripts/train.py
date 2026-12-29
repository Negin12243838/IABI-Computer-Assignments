"""Training loop: bag-level loss + CLAM instance-level loss.

Regularisation: patch dropout (train only), gradient clipping, label smoothing, dropout in the
model, early stopping and LR scheduling on validation AUC (the validation set is small, so
val_loss alone is noisy).

Bags have different sizes, so a "batch" is one slide: the loaders yield
(features (N, FEATURE_DIM), label (0-d tensor), slide_id) and len(loader) = number of slides.

"""
import os

import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader

from config import cfg
from dataset import bag_collate_fn, make_train_val_datasets
from model import CLAM_SB
from utils import make_output_dirs, set_seed


def patch_dropout(features: torch.Tensor, p: float) -> torch.Tensor:
    """Randomly keep a (1 - p) fraction of a bag's patches (train time only)."""
    n = features.shape[0]
    n_keep = max(1, round(n * (1 - p)))             # always keep at least one patch
    if n_keep >= n:
        return features
    return features[torch.randperm(n, device=features.device)[:n_keep]]


def compute_loss(results, label, bag_loss_fn):
    """BAG_WEIGHT * bag loss + (1 - BAG_WEIGHT) * instance loss."""
    bag_loss = bag_loss_fn(results["logits"], label.view(1))
    if "instance_loss" not in results:              # model was called without instance_eval / label
        return bag_loss
    return cfg.BAG_WEIGHT * bag_loss + (1 - cfg.BAG_WEIGHT) * results["instance_loss"]


def train_one_epoch(model, loader, optimizer, bag_loss_fn, device):
    """One pass over the training slides. Returns (mean loss, accuracy)."""
    model.train()
    total_loss, correct = 0.0, 0
    for features, label, _ in loader:
        features = patch_dropout(features, cfg.PATCH_DROPOUT_P).to(device)
        label = label.view(1).to(device)

        results = model(features, label=label, instance_eval=True)
        loss = compute_loss(results, label, bag_loss_fn)

        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), cfg.GRAD_CLIP_NORM)
        optimizer.step()

        total_loss += loss.item()
        correct += int(results["Y_hat"].item() == label.item())
    return total_loss / len(loader), correct / len(loader)


@torch.no_grad()
def validate(model, loader, bag_loss_fn, device):
    """Full bags, no gradients. Returns (mean loss, accuracy, AUC); AUC is NaN with one class only."""
    model.eval()
    total_loss, labels, probs, preds = 0.0, [], [], []
    for features, label, _ in loader:
        label = label.view(1).to(device)
        results = model(features.to(device), label=label, instance_eval=True)   # same loss as training
        total_loss += compute_loss(results, label, bag_loss_fn).item()
        labels.append(label.item())
        probs.append(results["Y_prob"][0, 1].item())
        preds.append(results["Y_hat"].item())

    accuracy = sum(p == y for p, y in zip(preds, labels)) / len(labels)
    auc = roc_auc_score(labels, probs) if len(set(labels)) > 1 else float("nan")
    return total_loss / len(loader), accuracy, auc


def _build_loaders():
    train_ds, val_ds = make_train_val_datasets()
    return (DataLoader(train_ds, batch_size=1, shuffle=True, collate_fn=bag_collate_fn),
            DataLoader(val_ds, batch_size=1, shuffle=False, collate_fn=bag_collate_fn))


def fit(verbose: bool = True):
    """Train with early stopping. Returns (best_metric, checkpoint_path, history DataFrame)."""
    set_seed(cfg.SEED)                  # same run whether or not earlier stages used the RNG
    make_output_dirs()
    device = cfg.DEVICE
    train_loader, val_loader = _build_loaders()

    model = CLAM_SB().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.LR, weight_decay=cfg.WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=cfg.LR_SCHEDULER_FACTOR, patience=cfg.LR_SCHEDULER_PATIENCE)
    bag_loss_fn = nn.CrossEntropyLoss(label_smoothing=cfg.LABEL_SMOOTHING)

    ckpt_path = os.path.join(cfg.CHECKPOINT_DIR, cfg.CHECKPOINT_NAME)
    sign = {"val_auc": 1, "val_loss": -1}[cfg.EARLY_STOP_METRIC]    # higher / lower is better
    best_score, bad_epochs, history = None, 0, []

    for epoch in range(1, cfg.MAX_EPOCHS + 1):
        lr = optimizer.param_groups[0]["lr"]
        train_loss, train_acc = train_one_epoch(model, train_loader, optimizer, bag_loss_fn, device)
        val_loss, val_acc, val_auc = validate(model, val_loader, bag_loss_fn, device)
        scheduler.step(val_auc)
        history.append({"epoch": epoch, "train_loss": train_loss, "train_acc": train_acc,
                        "val_loss": val_loss, "val_acc": val_acc, "val_auc": val_auc, "lr": lr})

        score = sign * history[-1][cfg.EARLY_STOP_METRIC]
        improved = best_score is None or score > best_score     # strict: a tie is not an improvement
        if improved:
            best_score, bad_epochs = score, 0
            torch.save(model.state_dict(), ckpt_path)
        else:
            bad_epochs += 1
        if verbose:
            print(f"epoch {epoch:02d} | train loss {train_loss:.4f} acc {train_acc:.3f} | "
                  f"val loss {val_loss:.4f} acc {val_acc:.3f} auc {val_auc:.4f} | lr {lr:.1e}"
                  f"{'  *' if improved else ''}")
        if bad_epochs >= cfg.EARLY_STOPPING_PATIENCE:
            if verbose:
                print(f"early stopping: no {cfg.EARLY_STOP_METRIC} improvement for {bad_epochs} epochs")
            break

    history = pd.DataFrame(history)
    history.to_csv(os.path.join(cfg.LOG_DIR, "training_history.csv"), index=False)
    return sign * best_score, ckpt_path, history
