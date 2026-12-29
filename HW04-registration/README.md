# Brain MRI registration with SyN and VoxelMorph

[All projects](../README.md) · HW04 · Neurite-OASIS

**What does faster registration cost in anatomical alignment?** SyN achieved higher Dice on 47 of 50 pairs. VoxelMorph retained about 88% of SyN’s gain over identity and took about 12 seconds per pair in the CPU timing sample.

![Anatomical alignment examples from the registration experiment](outputs/figures/fig7_qualitative.png)

| Method | Mean Dice ± SD | CPU seconds per pair | GPU seconds per pair |
|---|---:|---:|---:|
| Identity | 0.5910 ± 0.0721 | No warp | No warp |
| ANTs SyN | **0.7823 ± 0.0367** | 375.11 | — |
| VoxelMorph | 0.7590 ± 0.0441 | 12.43 | 0.995 |

The timing comparison excludes training. VoxelMorph’s CPU estimate covers five pairs. The two CPUs used four threads but had different clock speeds. GPU inference was measured on a Tesla T4. Training took about 20 hours, so the number of future registrations matters.

## Experiment design

- **Data.** I used 414 affine-aligned 3D scans, split into [324 training](SPLIT_DIR/train_list.txt), [40 validation](SPLIT_DIR/val_list.txt) and [50 test](SPLIT_DIR/test_list.txt) subjects. Each test scan was registered to the next, wrapping around at the end. This reuses subjects across pairs.
- **Learning.** The [notebook](registration.ipynb) trains VoxelMorph for 100 epochs using local normalized cross-correlation and a velocity gradient penalty. Seven integration steps convert velocity to displacement. The best validation Dice occurred at epoch 100.
- **Evaluation.** I compared identity, per-pair ANTs SyN optimization and VoxelMorph inference on the same pairs, averaging overlap over 34 shared structures. Neither estimated method produced a measured nonpositive Jacobian determinant in this test. This check cannot establish accuracy by itself.

![Paired Dice measurements for the registration methods](outputs/figures/fig3_paired.png)

[Summary](outputs/summary.csv) · [Per-structure Dice](outputs/figures/fig4_dice_per_structure.png) · [SyN pairs](outputs/results_SyN.json) · [VoxelMorph pairs](outputs/results_VoxelMorph.json) · [Training curves](outputs/figures/fig1_training_curves.png)

## Run the notebook

Launch Jupyter from this folder with PyTorch installed. Follow the notebook’s dataset reference and access terms to obtain Neurite-OASIS. Set `OASIS_DIR` to the directory containing the subject folders. Keep the supplied `SPLIT_DIR` alongside the notebook. Review the setup and run-control cells before launching training or the CPU SyN loop. The [recorded environment](outputs/env_info.json) documents the original run.

The split files retain the original subject order with machine-specific prefixes removed. The repository checker verifies the pairs against that order. Saved measurements and figures are available independently of model checkpoints.
