# Intelligent Analysis of Biomedical Images

**Negin Raki** · Electrical Engineering, Sharif University of Technology  
Practical coursework with Dr. Rohban · Fall 2026 · HW02–04

I used four imaging problems to study what a model preserves when it reconstructs, restores, aligns or classifies an image. In microscopy, for example, two filters earned the same similarity score while producing opposite errors in nuclear texture.

![One accelerated MRI slice reconstructed with four methods](HW02-reconstruction/figures/comparison-0.png)

*An MRI example from the test set. The values above each reconstruction are PSNR in dB and SSIM for this slice. The table below summarizes entire test sets.*

| Project | Question | Main finding |
|---|---|---|
| [02 · MRI and CT reconstruction](HW02-reconstruction/README.md) | Does enforcing measurement consistency improve reconstruction? | Unrolling gained **0.70 dB** over U-Net on MRI. On CT the ranking depended on the metric. |
| [03 · Fluorescence microscopy](HW03-microscopy/README.md) | Does denoising preserve nuclear texture? | Gaussian and Wiener both scored **0.905 SSIM**, yet retained **45% and 178%** of reference contrast. |
| [04 · Brain MRI registration](HW04-registration/README.md) | How much alignment accuracy does faster inference cost? | On 50 pairs, SyN achieved **0.782 Dice** and VoxelMorph **0.759**. |
| [04 · Computational pathology](HW04-pathology/README.md) | How much evidence does a slide classifier need? | Attention-selected patches retained nearly all of the **0.954 AUROC** at a budget of 25, but specificity fell. |

## Explore the evidence

Each project links the implementation to the experiment, figures, saved measurements and limitations. Start with the reconstruction comparison for inverse problems or the microscopy study for quantitative image analysis.

Run `python check_results.py` from this directory with Python 3.10+ to inspect the archived results without a GPU or downloads. The [script](check_results.py) recomputes reconstruction means, nuclear contrast and registration Dice. For pathology it checks the exported metrics and reads the ablation table. Individual slide predictions are unavailable for recomputing the full ROC curve.

## Scope and attribution

These are coursework experiments built on course starter code and specified protocols. The project pages distinguish external data and pretrained features from the models and analyses I worked on. Figures and measurements come from the submitted experiments. No raw dataset, trained checkpoint or clinical deployment is included. Follow the source datasets’ terms for independent use.
