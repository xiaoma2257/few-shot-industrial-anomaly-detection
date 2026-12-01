"""Turn a saved continuous template heatmap into a display region.

Opening removes isolated responses and closing fills small gaps. Detection
scores and pixel AUROC continue to use the saved continuous heatmap.
"""
from pathlib import Path
import argparse
import csv

import cv2
import numpy as np
from PIL import Image


def anomaly_region(heatmap, threshold):
    if heatmap.ndim != 2 or not np.isfinite(heatmap).all() or not np.isfinite(threshold):
        raise ValueError("Expected a finite 2-D heatmap and finite threshold")
    binary = (heatmap > threshold).astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    opened = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
    return cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel).astype(bool)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.run / "predictions.csv").open(encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    summary = []
    for row in rows:
        path = Path(row["path"])
        key = f"{path.parent.name}_{path.stem}"
        with np.load(args.run / f"{key}.npz") as data:
            region = anomaly_region(data["anomaly_map"], float(row["threshold"]))
            truth = data["mask"]
            intersection = int(np.count_nonzero(region & truth))
        Image.fromarray(region.astype(np.uint8) * 255).save(args.output / f"{key}.png")
        summary.append({"sample": key, "decision": row["decision"],
                        "region_pixels": int(region.sum()), "overlap_pixels": intersection})
    assert len(summary) == len({row["sample"] for row in summary})
    with (args.output / "regions.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    print(f"Exported {len(summary)} binary regions")


if __name__ == "__main__":
    main()
