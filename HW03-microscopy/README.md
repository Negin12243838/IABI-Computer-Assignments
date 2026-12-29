# Does denoising preserve nuclear texture?

[All projects](../README.md) · HW03 · Fluorescence microscopy

Gaussian and local Wiener filtering both reached **0.905 mean SSIM**. Under Gaussian smoothing the nuclei lost more than half their reference contrast. Under Wiener filtering contrast rose to nearly twice its reference value. That difference matters if texture is the measurement a downstream experiment uses.

![Comparison of nuclear feature preservation across restoration methods](figures/analysis-10.png)

## Test results

| Input or restoration | PSNR (dB) ↑ | SSIM ↑ | Mean intensity | Intensity SD | Texture contrast |
|---|---:|---:|---:|---:|---:|
| Single frame | 25.74 | 0.456 | 103.1% | 129.7% | 288.7% |
| Gaussian | 30.93 | 0.905 | 99.9% | 93.9% | 45.2% |
| Local Wiener | 30.18 | 0.905 | 102.6% | 116.2% | 177.6% |
| Richardson–Lucy | 25.02 | 0.430 | 104.3% | 137.4% | 352.3% |
| CARE-style U-Net | **34.96** | **0.946** | 98.2% | 93.8% | **76.3%** |

The last three columns are ratios to the 50-frame reference. **100% is the target.** CARE came closest on texture, yet still lost 23.7% of the reference contrast on average. The reference itself is a frame average and may retain noise.

## How I measured it

- **Split and normalization.** I kept repeated captures of each field together. Training-set percentiles were estimated separately for confocal, two-photon and widefield microscopy. See the [manifest](data/manifest.csv) and [configuration](configs/assignment.json).
- **Restoration.** I compared [three classical methods](src/hw3/restoration.py) with a [CARE-style network](src/hw3/model.py) trained on 128 × 128 crops with [L1 loss](src/hw3/train.py). Classical parameters were chosen by validation SSIM.
- **Measurement.** The [CellProfiler pipeline](cellprofiler/HW3_measurements_completed.cppipe) measures nuclear features in the reference and restoration. For scale-3 Haralick contrast I averaged four directions, then compared object means within each image.
- **Aggregation.** I averaged four captures within each field before averaging nine microscope–field units. This avoids counting 36 related captures as independent fields. See [analysis code](src/hw3/analyze.py), [image metadata](measurements/Image.csv) and [nuclear measurements](measurements/Nuclei.csv).

![Microscopy experiment results by condition](figures/analysis-11.png)

## Reproduce the workflow

Use a separate Python environment and supply the [FMD subset](data/LICENSES.md) at the relative paths in the manifest. From this folder run

```bash
python -m pip install -e .
python scripts/train_care.py
python scripts/generate_restorations.py
python scripts/make_cellprofiler_csv.py
```

Load the resulting CSV into the supplied CellProfiler pipeline. Export measurements to `outputs/cellprofiler_measurements/`, then run `python scripts/analyze_results.py`. Keep the image order consistent. The archived image table retains only measurement identifiers, counts and metadata. The repository-level checker can recompute contrast without the raw images. PSNR and SSIM are transcribed from Tables 9–10 of my practical report.
