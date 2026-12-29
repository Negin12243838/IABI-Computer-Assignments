from __future__ import annotations

import argparse
import csv
import json
import random
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from .data import RandomPatchDataset, fit_normalization, load_manifest, save_normalization
from .model import CAREUNet


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    loss_function: torch.nn.Module,
    device: torch.device,
    scaler: torch.amp.GradScaler,
    use_amp: bool,
) -> float:
    """Train for one epoch and return sample-weighted mean loss.

    TODO: enable training mode; move each batch to `device`; clear gradients;
    run the forward/loss calculation under autocast when enabled; perform the
    scaled backward, optimizer, and scaler steps; and accumulate a loss that is
    weighted by batch size.
    """
    model.train()  # enables training-only behaviour (none here, but good practice)
    weighted_loss = 0.0
    seen_samples = 0

    for inputs, targets in loader:
        inputs = inputs.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        # Clear gradients from the previous step. set_to_none is slightly faster
        # and uses less memory than filling the gradients with zeros.
        optimizer.zero_grad(set_to_none=True)

        # Mixed precision: run the forward pass in float16 where it is safe.
        # When use_amp is False this context does nothing.
        with torch.autocast(device_type=device.type, enabled=use_amp):
            predictions = model(inputs)
            loss = loss_function(predictions, targets)

        # The GradScaler multiplies the loss before backward() so that small
        # float16 gradients do not underflow to zero, then undoes it in step().
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        # L1Loss averages over the batch; multiplying by the batch size turns
        # it back into a sum, so the epoch mean is per sample, not per batch.
        batch_size = inputs.shape[0]
        weighted_loss += loss.item() * batch_size
        seen_samples += batch_size

    return weighted_loss / max(seen_samples, 1)


def validate_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    loss_function: torch.nn.Module,
    device: torch.device,
    use_amp: bool,
) -> float:
    """Evaluate one epoch without gradients and return mean loss.

    TODO: use evaluation and inference modes, move batches to `device`, apply
    autocast consistently with training, and calculate a sample-weighted mean.
    """
    model.eval()  # switch off training-only behaviour
    weighted_loss = 0.0
    seen_samples = 0

    # inference_mode: no autograd graph is built, so validation uses less memory
    # and runs faster. Validation must never update the weights.
    with torch.inference_mode(), torch.autocast(device_type=device.type, enabled=use_amp):
        for inputs, targets in loader:
            inputs = inputs.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            loss = loss_function(model(inputs), targets)

            batch_size = inputs.shape[0]
            weighted_loss += loss.item() * batch_size
            seen_samples += batch_size

    return weighted_loss / max(seen_samples, 1)


def build_checkpoint(
    model: torch.nn.Module,
    model_config: dict,
    normalization: dict,
    epoch: int,
    validation_l1: float,
    train_rows: pd.DataFrame,
    validation_rows: pd.DataFrame,
    test_rows: pd.DataFrame,
) -> dict:
    """Build the reproducible best-model checkpoint required by generation.

    TODO: return a dictionary containing `model_state`, `model_config`,
    `normalization`, `epoch`, `validation_l1`, `loss`, and a `split` dictionary
    with sorted train/validation/test FOV lists. Store CPU-compatible state
    tensors so the checkpoint can be loaded on a machine without a GPU.
    """
    def fov_list(rows: pd.DataFrame) -> list[int]:
        # Plain sorted Python ints, so the split is easy to read and compare.
        return sorted(int(fov) for fov in rows.fov.unique())

    # .cpu() makes the checkpoint loadable on a machine without a GPU.
    state = {name: tensor.detach().cpu() for name, tensor in model.state_dict().items()}
    return {
        "model_state": state,
        "model_config": dict(model_config),
        # Stored so generation can verify it uses the same normalization
        # that training used (see generate.py).
        "normalization": normalization,
        "epoch": int(epoch),
        "validation_l1": float(validation_l1),
        "loss": "L1",
        "split": {
            "train": fov_list(train_rows),
            "validation": fov_list(validation_rows),
            "test": fov_list(test_rows),
        },
    }


def fit_model(
    model: torch.nn.Module,
    train_loader: DataLoader,
    validation_loader: DataLoader,
    train_data: RandomPatchDataset,
    optimizer: torch.optim.Optimizer,
    scheduler,
    loss_function: torch.nn.Module,
    device: torch.device,
    scaler: torch.amp.GradScaler,
    use_amp: bool,
    epochs: int,
    early_stopping_patience: int,
    checkpoint_path: Path,
    checkpoint_context: dict,
) -> list[dict]:
    """Run CARE optimization, early stopping, and best-checkpoint saving.

    TODO: for each epoch, update the patch dataset epoch, call `train_epoch`
    and `validate_epoch`, step the scheduler with validation L1, record epoch,
    train/validation loss, learning rate, and duration, and print a concise
    progress line. Save a checkpoint only when validation improves. Stop after
    the configured number of consecutive non-improving epochs. Return the full
    history and ensure at least one checkpoint is written.
    """
    history: list[dict] = []
    best_validation_l1 = float("inf")
    epochs_without_improvement = 0

    for epoch in range(1, epochs + 1):
        started = time.perf_counter()
        train_data.set_epoch(epoch)                      # new random crops each epoch
        learning_rate = optimizer.param_groups[0]["lr"]  # learning rate used this epoch

        train_l1 = train_epoch(model, train_loader, optimizer, loss_function, device, scaler, use_amp)
        validation_l1 = validate_epoch(model, validation_loader, loss_function, device, use_amp)
        if not np.isfinite(validation_l1):
            raise RuntimeError(f"Validation loss became non-finite at epoch {epoch}")

        # ReduceLROnPlateau halves the learning rate after several epochs with no
        # validation gain. It is stepped with the validation loss, never the training loss.
        scheduler.step(validation_l1)
        seconds = time.perf_counter() - started

        history.append({
            "epoch": epoch,
            "train_l1": train_l1,
            "validation_l1": validation_l1,
            "learning_rate": learning_rate,
            "seconds": seconds,
        })
        print(
            f"epoch {epoch:03d} | train L1 {train_l1:.4f} | "
            f"validation L1 {validation_l1:.4f} | lr {learning_rate:.2e} | {seconds:.1f}s"
        )

        if validation_l1 < best_validation_l1:
            # New best model: overwrite the checkpoint. The file on disk is
            # always the best epoch so far, not the last one.
            best_validation_l1 = validation_l1
            epochs_without_improvement = 0
            torch.save(
                build_checkpoint(
                    model,
                    checkpoint_context["model_config"],
                    checkpoint_context["normalization"],
                    epoch,
                    validation_l1,
                    checkpoint_context["train_rows"],
                    checkpoint_context["validation_rows"],
                    checkpoint_context["test_rows"],
                ),
                checkpoint_path,
            )
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= early_stopping_patience:
                print(f"Early stopping after {epoch} epochs (no gain for {early_stopping_patience}).")
                break

    return history


def train_care(config_path: Path, manifest_path: Path, output_dir: Path) -> Path:
    """Supplied orchestration around the student-implemented training pieces."""
    config = json.loads(config_path.read_text(encoding="utf-8"))
    training = config["training"]
    seed = int(config["seed"])
    seed_everything(seed)

    manifest = load_manifest(manifest_path)
    train_rows = manifest[manifest.split == "train"]
    validation_rows = manifest[manifest.split == "validation"]
    test_rows = manifest[manifest.split == "test"]
    assert not set(train_rows.fov) & (set(validation_rows.fov) | set(test_rows.fov))
    assert not set(validation_rows.fov) & set(test_rows.fov)

    normalization = fit_normalization(train_rows, config["normalization"]["percentiles"])
    output_dir.mkdir(parents=True, exist_ok=True)
    save_normalization(normalization, output_dir / "normalization.json")

    train_data = RandomPatchDataset(
        train_rows, normalization, training["patch_size"], training["patches_per_epoch"], seed, True
    )
    validation_data = RandomPatchDataset(
        validation_rows, normalization, training["patch_size"], training["validation_patches"],
        seed + 1_000_000, False,
    )
    loader_options = dict(
        batch_size=int(training["batch_size"]), num_workers=0, shuffle=False,
        pin_memory=torch.cuda.is_available(),
    )
    train_loader = DataLoader(train_data, **loader_options)
    validation_loader = DataLoader(validation_data, **loader_options)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = CAREUNet(**config["model"]).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=float(training["learning_rate"]),
        weight_decay=float(training["weight_decay"]),
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=float(training["scheduler_factor"]),
        patience=int(training["scheduler_patience"]),
    )
    loss_function = torch.nn.L1Loss()
    use_amp = bool(training["mixed_precision"] and device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    checkpoint_path = output_dir / "best.pt"
    training_started = time.perf_counter()

    history = fit_model(
        model=model,
        train_loader=train_loader,
        validation_loader=validation_loader,
        train_data=train_data,
        optimizer=optimizer,
        scheduler=scheduler,
        loss_function=loss_function,
        device=device,
        scaler=scaler,
        use_amp=use_amp,
        epochs=int(training["epochs"]),
        early_stopping_patience=int(training["early_stopping_patience"]),
        checkpoint_path=checkpoint_path,
        checkpoint_context={
            "model_config": config["model"],
            "normalization": normalization,
            "train_rows": train_rows,
            "validation_rows": validation_rows,
            "test_rows": test_rows,
        },
    )
    if not history or not checkpoint_path.exists():
        raise RuntimeError("Training must return history and save a best checkpoint")

    with (output_dir / "history.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=history[0].keys())
        writer.writeheader()
        writer.writerows(history)

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot([row["epoch"] for row in history], [row["train_l1"] for row in history], label="train")
    ax.plot([row["epoch"] for row in history], [row["validation_l1"] for row in history], label="validation")
    ax.set(xlabel="Epoch", ylabel="L1 loss", title="CARE training history")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "training_history.png", dpi=180)
    plt.close(fig)

    best_record = min(history, key=lambda row: row["validation_l1"])
    hardware = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
    summary = {
        "device": str(device),
        "hardware": hardware,
        "completed_epochs": len(history),
        "best_epoch": int(best_record["epoch"]),
        "best_validation_l1": float(best_record["validation_l1"]),
        "wall_seconds": time.perf_counter() - training_started,
        "maximum_patch_presentations": int(training["epochs"]) * int(training["patches_per_epoch"]),
        "maximum_optimizer_steps": (
            int(training["epochs"]) * int(training["patches_per_epoch"]) // int(training["batch_size"])
        ),
    }
    (output_dir / "run_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return checkpoint_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the assignment CARE-style U-Net")
    parser.add_argument("--config", type=Path, default=Path("configs/assignment.json"))
    parser.add_argument("--manifest", type=Path, default=Path("data/manifest.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/care"))
    args = parser.parse_args()
    print(train_care(args.config, args.manifest, args.output_dir))


if __name__ == "__main__":
    main()
