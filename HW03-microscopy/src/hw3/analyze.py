from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .io_utils import load_image, load_manifest
from .metrics import image_quality


KEYS = ["ImageNumber", "microscope", "fov", "capture", "condition"]
PRESERVATION_METRICS = [
    "mean_intensity_preservation_percent",
    "std_intensity_preservation_percent",
    "contrast3_preservation_percent",
]


def preservation_percent(restored: pd.Series, reference: pd.Series) -> float:
    """Return 100 times the ratio of restored and reference object means."""
    restored_mean = float(np.mean(restored.to_numpy(dtype=float)))
    reference_mean = float(np.mean(reference.to_numpy(dtype=float)))
    if np.isclose(reference_mean, 0.0):
        return float("nan")
    return 100.0 * restored_mean / reference_mean


def analyze_quality(manifest: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for index, row in manifest.reset_index(drop=True).iterrows():
        rows.append({
            "ImageNumber": index + 1,
            "microscope": row.microscope,
            "fov": int(row.fov),
            "capture": int(row.capture),
            "condition": row.condition,
            **image_quality(load_image(row.reference_path), load_image(row.image_path)),
        })
    return pd.DataFrame(rows)


def analyze_features(manifest: pd.DataFrame, nuclei_csv: Path) -> pd.DataFrame:
    nuclei = pd.read_csv(nuclei_csv)
    restored_contrast = [f"Texture_Contrast_Restored_3_0{i}_256" for i in range(4)]
    reference_contrast = [f"Texture_Contrast_GT_3_0{i}_256" for i in range(4)]
    required = [
        "ImageNumber",
        "Intensity_MeanIntensity_Restored", "Intensity_MeanIntensity_GT",
        "Intensity_StdIntensity_Restored", "Intensity_StdIntensity_GT",
        *restored_contrast, *reference_contrast,
    ]
    missing = set(required) - set(nuclei.columns)
    if missing:
        raise ValueError(f"Missing CellProfiler measurement columns: {sorted(missing)}")
    nuclei["Contrast3_Restored"] = nuclei[restored_contrast].mean(axis=1)
    nuclei["Contrast3_GT"] = nuclei[reference_contrast].mean(axis=1)
    rows = []
    for image_number, group in nuclei.groupby("ImageNumber", sort=True):
        rows.append({
            "ImageNumber": image_number,
            "mean_intensity_preservation_percent": preservation_percent(
                group.Intensity_MeanIntensity_Restored, group.Intensity_MeanIntensity_GT
            ),
            "std_intensity_preservation_percent": preservation_percent(
                group.Intensity_StdIntensity_Restored, group.Intensity_StdIntensity_GT
            ),
            "contrast3_preservation_percent": preservation_percent(
                group.Contrast3_Restored, group.Contrast3_GT
            ),
        })
    per_image = pd.DataFrame(rows)
    metadata = manifest.reset_index(drop=True).reset_index(names="zero_index")
    metadata["ImageNumber"] = metadata.zero_index + 1
    metadata = metadata.rename(columns={"method": "condition"})
    return per_image.merge(
        metadata[["ImageNumber", "microscope", "fov", "capture", "condition"]],
        on="ImageNumber",
        validate="one_to_one",
    )


def aggregate_by_fov(per_image: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    metrics = [column for column in per_image.columns if column not in KEYS]
    per_fov = per_image.groupby(["condition", "microscope", "fov"], as_index=False)[metrics].mean()
    grouped = per_fov.groupby("condition", as_index=False)[metrics]
    summary = grouped.mean()
    spread = grouped.std()
    for metric in metrics:
        summary[f"{metric}_sd"] = spread[metric]
    return per_fov, summary


def rankings(summary: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for metric in ["psnr", "ssim"]:
        ordered = summary.sort_values(metric, ascending=False).condition.tolist()
        rows.extend(
            {"metric": metric, "rank": rank, "condition": condition}
            for rank, condition in enumerate(ordered, 1)
        )
    for metric in PRESERVATION_METRICS:
        ordered = summary.assign(distance=(summary[metric] - 100).abs()).sort_values("distance").condition.tolist()
        rows.extend(
            {"metric": metric, "rank": rank, "condition": condition}
            for rank, condition in enumerate(ordered, 1)
        )
    return pd.DataFrame(rows)


def plots(per_fov: pd.DataFrame, summary: pd.DataFrame, output: Path) -> None:
    colors = dict(raw="#4C78A8", gaussian="#F58518", wiener="#54A24B", richardson_lucy="#E45756", care_fmd="#8E5A4A")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
    for condition, group in per_fov.groupby("condition"):
        axes[0].scatter(group.psnr, group.contrast3_preservation_percent, label=condition, color=colors[condition])
        axes[1].scatter(group.ssim, group.std_intensity_preservation_percent, color=colors[condition])
    for ax in axes:
        ax.axhline(100, color="black", linestyle="--", linewidth=1)
    axes[0].set(xlabel="PSNR (dB)", ylabel="Scale-3 contrast preservation (%)")
    axes[1].set(xlabel="SSIM", ylabel="Intensity-SD preservation (%)")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(output / "quality_vs_measurements.png", dpi=180)
    plt.close(fig)

    metrics = ["psnr", "ssim", *PRESERVATION_METRICS]
    titles = ["PSNR", "SSIM", "Mean-intensity preservation (%)", "Intensity-SD preservation (%)", "Scale-3 contrast preservation (%)"]
    order = ["raw", "gaussian", "wiener", "richardson_lucy", "care_fmd"]
    fig, axes = plt.subplots(2, 3, figsize=(12, 8))
    for ax, metric, title in zip(axes.flat, metrics, titles):
        values = summary.set_index("condition").loc[order, metric]
        ax.bar(range(len(order)), values, color=[colors[c] for c in order])
        ax.set_title(title)
        ax.set_xticks(range(len(order)), order, rotation=25, ha="right")
        if metric in PRESERVATION_METRICS:
            ax.axhline(100, color="black", linestyle="--", linewidth=1)
    axes.flat[-1].axis("off")
    fig.tight_layout()
    fig.savefig(output / "method_comparison.png", dpi=180)
    plt.close(fig)


def representative_images(manifest: pd.DataFrame, output: Path) -> None:
    """Save one reference plus five-condition visual comparison."""
    output.mkdir(exist_ok=True)
    microscope = sorted(manifest.microscope.unique())[0]
    subset = manifest[(manifest.microscope == microscope) & (manifest.capture == 1)]
    fov = int(subset.fov.min())
    subset = subset[subset.fov == fov]
    reference = load_image(subset.iloc[0].reference_path)
    fig, axes = plt.subplots(2, 3, figsize=(12, 8))
    axes.flat[0].imshow(reference, cmap="gray", vmin=0, vmax=.8)
    axes.flat[0].set_title("50-frame reference")
    axes.flat[0].axis("off")
    for ax, (_, row) in zip(axes.flat[1:], subset.iterrows()):
        ax.imshow(load_image(row.image_path), cmap="gray", vmin=0, vmax=.8)
        ax.set_title(row.condition)
        ax.axis("off")
    fig.suptitle(f"{microscope}, FOV {fov}: reference and five evaluated conditions")
    fig.tight_layout()
    fig.savefig(output / "representative_images.png", dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=Path("outputs/evaluation_manifest.csv"))
    parser.add_argument("--measurements-dir", type=Path, default=Path("outputs/cellprofiler_measurements"))
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest = load_manifest(args.manifest)
    quality = analyze_quality(manifest)
    features = analyze_features(manifest, args.measurements_dir / "Nuclei.csv")
    combined = quality.merge(features, on=KEYS, validate="one_to_one")
    per_fov, summary = aggregate_by_fov(combined)
    combined.to_csv(args.output_dir / "per_image_results.csv", index=False)
    per_fov.to_csv(args.output_dir / "per_fov_results.csv", index=False)
    summary.to_csv(args.output_dir / "method_summary.csv", index=False)
    rankings(summary).to_csv(args.output_dir / "rankings.csv", index=False)
    plots(per_fov, summary, args.output_dir)
    representative_images(manifest, args.output_dir / "figures")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
