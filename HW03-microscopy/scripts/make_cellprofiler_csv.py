"""Convert the generated evaluation manifest to a portable CellProfiler table."""
from __future__ import annotations

from pathlib import Path

import pandas as pd


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    manifest_path = root / "outputs" / "evaluation_manifest.csv"
    manifest = pd.read_csv(manifest_path)
    required = {
        "image_id", "microscope", "fov", "capture", "condition",
        "frames", "image_path", "reference_path",
    }
    missing = required - set(manifest.columns)
    if missing:
        raise ValueError(f"Evaluation manifest is missing columns: {sorted(missing)}")
    if len(manifest) != 180:
        raise ValueError(f"Expected 180 rows (36 tests x 5 conditions), got {len(manifest)}")
    rows = []
    for row in manifest.itertuples(index=False):
        image = (root / row.image_path).resolve()
        reference = (root / row.reference_path).resolve()
        if not image.is_file() or not reference.is_file():
            raise FileNotFoundError(f"Missing generated image or reference for {row.image_id}")
        rows.append({
            "Image_FileName_Restored": image.name,
            "Image_PathName_Restored": str(image.parent),
            "Image_FileName_GT": reference.name,
            "Image_PathName_GT": str(reference.parent),
            "Metadata_ImageID": row.image_id,
            "Metadata_Microscope": row.microscope,
            "Metadata_Field": int(row.fov),
            "Metadata_Capture": int(row.capture),
            "Metadata_Method": row.condition,
            "Metadata_Frames": int(row.frames),
        })
    output = root / "cellprofiler_input.csv"
    pd.DataFrame(rows).to_csv(output, index=False)
    print(f"Wrote {len(rows)} rows to {output}")


if __name__ == "__main__":
    main()
