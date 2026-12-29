from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile
import torch

from .data import fit_normalization, load_pair, load_manifest, save_normalization
from .metrics import image_quality
from .model import CAREUNet, predict_tiled
from .restoration import gaussian_restore, richardson_lucy_restore, wiener_restore


def select_classical_parameters(validation: pd.DataFrame, config: dict, normalization: dict) -> tuple[pd.DataFrame, dict]:
    search = config["classical_search"]
    pairs = [load_pair(row, normalization) for _, row in validation.iterrows()]
    trials = []
    candidates = []
    for sigma in search["gaussian_sigmas"]:
        candidates.append(("gaussian", {"sigma": sigma}, lambda x, s=sigma: gaussian_restore(x, s)))
    for window in search["wiener_windows"]:
        candidates.append(("wiener", {"window": window}, lambda x, w=window: wiener_restore(x, w)))
    for sigma in search["richardson_lucy_psf_sigmas"]:
        for iterations in search["richardson_lucy_iterations"]:
            candidates.append((
                "richardson_lucy", {"psf_sigma": sigma, "iterations": iterations, "padding": search["richardson_lucy_padding"]},
                lambda x, s=sigma, n=iterations: richardson_lucy_restore(x, s, n, search["richardson_lucy_padding"]),
            ))
    for method, parameters, restore in candidates:
        scores = [image_quality(target, np.clip(restore(raw), 0, 1)) for raw, target in pairs]
        trials.append({"method": method, **parameters,
                       "mean_ssim": np.mean([s["ssim"] for s in scores]),
                       "mean_psnr": np.mean([s["psnr"] for s in scores])})
    frame = pd.DataFrame(trials)
    selected = {}
    for method, group in frame.groupby("method"):
        row = group.loc[group.mean_ssim.idxmax()].dropna().to_dict()
        values = {k: v for k, v in row.items() if k not in {"method", "mean_ssim", "mean_psnr"}}
        if method == "wiener":
            values["window"] = int(values["window"])
        if method == "richardson_lucy":
            values["iterations"] = int(values["iterations"])
            values["padding"] = int(values["padding"])
        selected[method] = values
    return frame, selected


def generate_test_outputs(
    test: pd.DataFrame, config: dict, normalization: dict, selected: dict,
    checkpoint: Path, output_dir: Path,
) -> pd.DataFrame:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    saved = torch.load(checkpoint, map_location=device, weights_only=False)
    if saved.get("normalization") != normalization:
        raise ValueError("Checkpoint and evaluation normalization policies differ")
    model = CAREUNet(**saved["model_config"]).to(device)
    model.load_state_dict(saved["model_state"]); model.eval()
    tile, halo = config["inference"]["tile_size"], config["inference"]["tile_halo"]
    restored_root, reference_root = output_dir / "restored", output_dir / "reference"
    output_root = output_dir.resolve().parent
    rows, written_reference = [], set()
    for _, record in test.iterrows():
        raw, target = load_pair(record, normalization)
        reference_name = f"{record.microscope}__BPAE_B__fov{int(record.fov)}.tif"
        reference_path = reference_root / reference_name
        reference_root.mkdir(parents=True, exist_ok=True)
        if reference_name not in written_reference:
            tifffile.imwrite(reference_path, np.round(np.clip(target, 0, 1) * 65535).astype(np.uint16))
            written_reference.add(reference_name)
        methods = {
            "raw": raw,
            "gaussian": gaussian_restore(raw, **selected["gaussian"]),
            "wiener": wiener_restore(raw, window=int(selected["wiener"]["window"])),
            "richardson_lucy": richardson_lucy_restore(
                raw,
                psf_sigma=float(selected["richardson_lucy"]["psf_sigma"]),
                iterations=int(selected["richardson_lucy"]["iterations"]),
                padding=int(selected["richardson_lucy"]["padding"]),
            ),
            "care_fmd": predict_tiled(model, raw, device, tile_size=tile, halo=halo),
        }
        for condition, prediction in methods.items():
            folder = restored_root / condition; folder.mkdir(parents=True, exist_ok=True)
            name = f"{record.microscope}__BPAE_B__fov{int(record.fov)}__c{int(record.capture)}__n01__{condition}.tif"
            path = folder / name
            tifffile.imwrite(path, np.round(np.clip(prediction, 0, 1) * 65535).astype(np.uint16))
            rows.append({
                "image_id": f"{record.microscope}_fov{int(record.fov)}_c{int(record.capture)}_{condition}",
                "microscope": record.microscope, "fov": int(record.fov), "capture": int(record.capture),
                "condition": condition, "frames": 1,
                "image_path": path.resolve().relative_to(output_root).as_posix(),
                "reference_path": reference_path.resolve().relative_to(output_root).as_posix(),
            })
    return pd.DataFrame(rows)


def run(config_path: Path, manifest_path: Path, checkpoint: Path, output_dir: Path) -> None:
    config = json.loads(config_path.read_text(encoding="utf-8"))
    manifest = load_manifest(manifest_path)
    normalization = fit_normalization(
        manifest[manifest.split == "train"], config["normalization"]["percentiles"]
    )
    trials, selected = select_classical_parameters(
        manifest[manifest.split == "validation"], config, normalization
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    save_normalization(normalization, output_dir / "normalization.json")
    trials.to_csv(output_dir / "parameter_selection.csv", index=False)
    (output_dir / "selected_parameters.json").write_text(json.dumps(selected, indent=2), encoding="utf-8")
    generated = generate_test_outputs(
        manifest[manifest.split == "test"], config, normalization, selected, checkpoint, output_dir
    )
    generated.to_csv(output_dir / "evaluation_manifest.csv", index=False)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/assignment.json"))
    parser.add_argument("--manifest", type=Path, default=Path("data/manifest.csv"))
    parser.add_argument("--checkpoint", type=Path, default=Path("outputs/care/best.pt"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    args = parser.parse_args()
    run(args.config, args.manifest, args.checkpoint, args.output_dir)
    print(f"Wrote restorations and evaluation manifest to {args.output_dir}")


if __name__ == "__main__":
    main()
