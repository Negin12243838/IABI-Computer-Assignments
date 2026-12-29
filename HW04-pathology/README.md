# Weakly supervised classification of lymph-node slides

[All projects](../README.md) · HW04 · CAMELYON16

**How many patches does the classifier need?** Keeping only the 25 highest-attention patches preserved almost all of the full model’s ranking performance. At the same decision threshold, however, the cost was a substantial drop in specificity.

| Test strategy | AUROC | Accuracy | Sensitivity | Specificity |
|---|---:|---:|---:|---:|
| Full slide bag | 0.9541 | 93.75% | 91.30% | 95.12% |
| Attention, 25 patches | 0.9539 | 85.94% | 97.83% | 79.27% |
| Random, 25 patches | 0.6626 | 72.97% | 29.13% | 97.56% |

![Performance across patch budgets](outputs/figures/topk_ablation.png)

I treated the patch-budget comparison as a test-set analysis. Selecting the highest-scoring patches still requires scoring the full bag. The smaller budget does not imply a proportional reduction in end-to-end compute.

## Implementation

1. [Load one bag per slide](scripts/dataset.py) from [FocusMIL’s precomputed CTransPath features](https://huggingface.co/datasets/Raymvp12/focusmil-camelyon16). The encoder and patch extraction come from FocusMIL. The implementation here starts from 768-dimensional vectors.
2. [Project each vector to 256 dimensions](scripts/model.py), assign a [gated attention score](scripts/attention.py) and pool the patches into one slide representation. The CLAM single-branch classifier combines slide loss and instance supervision with weights 0.7 and 0.3.
3. [Select a checkpoint](scripts/train.py) using validation performance. The selected epoch was 14. The feature archive calls the official test partition `val`, so [the configuration](scripts/config.py) maps this to test and reserves a separate validation set from training slides.
4. Compare [patch-selection strategies](scripts/ablation.py) and check [localization](scripts/localization.py) against patch annotations. Of 46 positive slides, 26 had at least 30 tumor patches and were eligible for the illustrated comparisons. The two slides below illustrate why a high slide score alone cannot establish lesion coverage.

| Strong localization | Missed coverage |
|---|---|
| ![Best localization example](outputs/figures/heatmap_best_test_040_pos.png) | ![Poor localization example](outputs/figures/heatmap_worst_test_113_pos.png) |

[Full test metrics](outputs/logs/test_metrics.csv) · [Ablation table](outputs/logs/topk_ablation.csv) · [Per-slide localization](outputs/logs/localization_per_slide.csv) · [Confusion matrix](outputs/figures/confusion_matrix.png) · [ROC](outputs/figures/roc_curve.png)

## Run

In a fresh environment, set `MIL_ROOT` to a writable working directory separate from the archived outputs. For macOS or Linux use

```bash
python -m pip install -r requirements.txt
export MIL_ROOT="$PWD/local-run"
python scripts/pipeline.py
```

The [pipeline](scripts/pipeline.py) downloads features and runs the stages in order. Use `--stages` for individual stages once their inputs exist. Results reflect one training run. The test set contains 128 slides. The full-bag AUROC is taken from the exported test metrics.
