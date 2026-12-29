"""Check the archived results with Python 3.10+ and no external dependencies."""
from pathlib import Path
import csv
import json
from statistics import mean
from collections import defaultdict

ROOT = Path(__file__).resolve().parent


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def check(actual, expected, tolerance=0.0001):
    if abs(actual - expected) <= tolerance:
        return
    raise ValueError(f"{actual} differs from {expected}")


def reconstruction():
    for folder in sorted((ROOT / "HW02-reconstruction/runs").glob("*/per_sample.csv")):
        result = json.loads(folder.with_name("results.json").read_text())
        samples = rows(folder)
        check(len(samples), result["n_test"])
        for key in ("psnr", "ssim", "nmse", "edge"):
            check(mean(float(x[key]) for x in samples), result["metrics"][key]["mean"])
        print(folder.parent.name, len(samples), "slices", round(result["metrics"]["psnr"]["mean"], 3), "dB")


def microscopy():
    folder = ROOT / "HW03-microscopy/measurements"
    nuclei = defaultdict(list)
    for row in rows(folder / "Nuclei.csv"):
        nuclei[row["ImageNumber"]].append(row)
    fields = defaultdict(lambda: defaultdict(list))
    for image in rows(folder / "Image.csv"):
        objects = nuclei[image["ImageNumber"]]
        def contrast(channel):
            return mean(float(obj[f"Texture_Contrast_{channel}_3_0{i}_256"])
                        for obj in objects for i in range(4))
        key = image["Metadata_Microscope"], image["Metadata_Field"]
        fields[image["Metadata_Method"]][key].append(100 * contrast("Restored") / contrast("GT"))
    expected = {"raw": 288.7, "gaussian": 45.2, "wiener": 177.6, "richardson_lucy": 352.3, "care_fmd": 76.3}
    check(len(fields), 5)
    for method, groups in fields.items():
        check(len(groups), 9)
        for captures in groups.values():
            check(len(captures), 4)
        contrast_mean = mean(mean(captures) for captures in groups.values())
        check(contrast_mean, expected[method], 0.05)
        print(method, round(contrast_mean, 1), "% contrast")


def registration():
    folder = ROOT / "HW04-registration"
    splits = [(folder / "SPLIT_DIR" / (s + "_list.txt")).read_text().splitlines()
              for s in ("train", "val", "test")]
    check(len(set(sum(splits, []))), 414)
    test = splits[-1]
    for row in rows(folder / "outputs/summary.csv"):
        method = row["method"]
        pairs = json.loads((folder / "outputs" / f"results_{method}.json").read_text())["pairs"]
        check(len(pairs), 50)
        for p in pairs:
            i = p["pair"]
            if (p["moving"], p["fixed"]) != (test[i], test[(i+1) % len(test)]):
                raise ValueError("Pair order differs from supplied split")
        score = mean(p["dice"] for p in pairs)
        check(score, float(row["Dice mean"]))
        print(method, round(score, 4), "Dice")


def pathology():
    folder = ROOT / "HW04-pathology/outputs/logs"
    metrics = {r[""]: float(r["value"]) for r in rows(folder / "test_metrics.csv")}
    check(metrics["AUC"], 0.9541)
    check(metrics["Accuracy"], 0.9375)
    print("Full bag", round(metrics["AUC"], 4), "AUROC")
    for row in rows(folder / "topk_ablation.csv"):
        if row["k"] == "25":
            print(row["strategy"], round(float(row["AUC"]), 4), "AUROC")


if __name__ == "__main__":
    reconstruction()
    microscopy()
    registration()
    pathology()
