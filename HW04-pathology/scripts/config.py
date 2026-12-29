"""Global configuration: the single source of truth for paths and hyper-parameters.

Features are the CTransPath patch features pre-extracted by FocusMIL
(https://huggingface.co/datasets/Raymvp12/focusmil-camelyon16).
Set the MIL_ROOT environment variable to change the working directory.
"""
import os

import torch


class Config:
    # ---- Paths ----
    ROOT = os.environ.get("MIL_ROOT", "/kaggle/working")
    DATA_ROOT = os.path.join(ROOT, "camelyon16_features")
    CHECKPOINT_DIR = os.path.join(ROOT, "checkpoints")
    OUTPUT_DIR = os.path.join(ROOT, "outputs")
    FIGURE_DIR = os.path.join(OUTPUT_DIR, "figures")
    LOG_DIR = os.path.join(OUTPUT_DIR, "logs")

    # ---- Dataset (Hugging Face) ----
    HF_REPO = "Raymvp12/focusmil-camelyon16"
    ENCODER_NAME = "CTransPath"
    ENCODER_FOLDER = "CTransPath_feature"
    FEATURE_DIM = 768
    PATCH_SIZE = 256
    MAGNIFICATION = "10x"
    FEATURE_DIR = os.path.join(DATA_ROOT, ENCODER_FOLDER)
    COORDS_REL_PATH = "froc_features/test_feats_coords_ctrans.h5"   # test split only
    COORDS_H5 = os.path.join(DATA_ROOT, COORDS_REL_PATH)
    # FocusMIL stores the official CAMELYON16 *test* split under the prefix "val".
    FILE_PREFIX = {"train": "train", "test": "val"}

    # ---- MIL model (CLAM single-branch) ----
    N_CLASSES = 2
    ATTN_HIDDEN_DIM = 256
    ATTN_DROPOUT = True
    FEATURE_PROJ_DROPOUT = 0.25
    K_SAMPLE = 8
    GATE = True

    # ---- Instance-level loss: "ce" | "margin" | "both" ----
    INSTANCE_LOSS_TYPE = "both"
    HARD_MARGIN = 0.3
    MARGIN_LOSS_WEIGHT = 0.5
    BAG_WEIGHT = 0.7

    # ---- Training ----
    SEED = 101758
    LR = 2e-4
    WEIGHT_DECAY = 1e-5
    MAX_EPOCHS = 50
    EARLY_STOPPING_PATIENCE = 10
    VAL_FRACTION = 0.15
    LABEL_SMOOTHING = 0.05
    GRAD_CLIP_NORM = 5.0
    PATCH_DROPOUT_P = 0.2
    EARLY_STOP_METRIC = "val_auc"          # "val_auc" | "val_loss"
    LR_SCHEDULER_PATIENCE = 5
    LR_SCHEDULER_FACTOR = 0.5
    CHECKPOINT_NAME = "best_model.pt"

    # ---- Patch-selection ablation ----
    TOPK_EVAL_LIST = [25, 50, 100, 250, 500, 1000, None]   # None = all patches
    N_RANDOM_SEEDS = 5
    ABLATION_FIXED_K = 100

    # ---- Localization / heatmaps ----
    LOCALIZATION_KS = (10, 50, 100)
    HEATMAP_TOPK = 50
    HEATMAP_MIN_TUMOR_PATCHES = 30      # slides with fewer tumor patches are micro-metastases

    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


cfg = Config()
