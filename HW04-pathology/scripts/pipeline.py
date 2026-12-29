"""End-to-end pipeline: data -> EDA -> split -> training -> evaluation -> ablation -> localization -> heatmaps.

Conceptual pipeline (the first three stages were run offline by FocusMIL):
    WSI -> tissue detection -> patch extraction -> CTransPath encoder      (pre-extracted)
        -> CLAM attention aggregation -> slide prediction                  (this code)

Usage:
    python pipeline.py                       # every stage
    python pipeline.py --stages train evaluate
    from pipeline import run_pipeline; run_pipeline(["evaluate", "ablation"])

Every stage reads what it needs from disk (checkpoint, CSVs), so stages can be run separately.
"""
import argparse
import os

import pandas as pd

from config import cfg
from utils import make_output_dirs, set_seed, setup_style


def _show(title: str, table) -> None:
    print(f"\n--- {title} ---")
    print(table.round(4).to_string() if hasattr(table, "round") else table)


def stage_download():
    import data_acquisition as da
    da.login_if_token()
    if da.data_present():
        print("[skip] data already downloaded")
    else:
        da.download_data()
        da.verify_checksums()
    da.check_feature_files()


def stage_eda():
    from eda import run_eda
    run_eda()


def stage_split():
    from dataset import make_train_val_datasets
    from utils import plot_split_balance
    train_ds, val_ds = make_train_val_datasets()
    plot_split_balance(train_ds, val_ds)


def stage_train():
    from train import fit
    from utils import plot_training_curves
    best_auc, ckpt_path, history = fit()
    print(f"best val_auc={best_auc:.4f} | checkpoint: {ckpt_path}")
    plot_training_curves(history)


def stage_evaluate():
    from evaluate import compute_metrics, get_predictions, load_best_model
    from utils import plot_confusion_matrix, plot_roc_curve
    labels, probs, preds = get_predictions(load_best_model())
    metrics = compute_metrics(labels, probs, preds)
    _show("test-set metrics", pd.Series(metrics, name="value"))
    pd.Series(metrics, name="value").to_csv(os.path.join(cfg.LOG_DIR, "test_metrics.csv"))
    plot_confusion_matrix(labels, preds)
    plot_roc_curve(labels, probs)


def stage_ablation():
    from ablation import run_ablation
    from evaluate import load_best_model
    from utils import plot_ablation, plot_ablation_at_k
    df = run_ablation(load_best_model())
    df.to_csv(os.path.join(cfg.LOG_DIR, "topk_ablation.csv"), index=False)
    _show("top-k patch-selection ablation", df)
    plot_ablation(df)
    plot_ablation_at_k(df, cfg.ABLATION_FIXED_K)


def stage_localization():
    from evaluate import load_best_model
    from localization import localization_eval
    per_slide, summary = localization_eval(load_best_model())
    per_slide.to_csv(os.path.join(cfg.LOG_DIR, "localization_per_slide.csv"), index=False)
    _show("localization summary", summary)


def stage_heatmaps():
    from evaluate import load_best_model
    from heatmap import generate_heatmaps
    per_slide = pd.read_csv(os.path.join(cfg.LOG_DIR, "localization_per_slide.csv"))
    generate_heatmaps(load_best_model(), per_slide)


STAGES = {
    "download": stage_download,
    "eda": stage_eda,
    "split": stage_split,
    "train": stage_train,
    "evaluate": stage_evaluate,
    "ablation": stage_ablation,
    "localization": stage_localization,
    "heatmaps": stage_heatmaps,
}


def run_pipeline(stages=None) -> None:
    """Run the given stages (default: all) in pipeline order."""
    stages = stages or list(STAGES)
    unknown = [s for s in stages if s not in STAGES]
    if unknown:
        raise ValueError(f"unknown stage(s) {unknown}; choose from {list(STAGES)}")

    make_output_dirs()
    set_seed(cfg.SEED)
    setup_style()
    print(f"device: {cfg.DEVICE} | encoder: {cfg.ENCODER_NAME} | root: {cfg.ROOT}")

    for name in (s for s in STAGES if s in stages):     # always in pipeline order
        print(f"\n{'=' * 70}\n[stage] {name}\n{'=' * 70}")
        STAGES[name]()


if __name__ == "__main__":
    import matplotlib
    matplotlib.use("Agg")      # headless run: figures are saved to FIGURE_DIR
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stages", nargs="+", choices=list(STAGES), help="stages to run (default: all)")
    run_pipeline(parser.parse_args().stages)
