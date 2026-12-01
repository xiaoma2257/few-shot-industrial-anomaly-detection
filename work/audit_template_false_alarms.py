"""Render real normal cases where the template detector alone flags NG."""
import csv
import json
from pathlib import Path

from benchmark_optimization import limit_cpu_threads
from baseline import CATEGORIES, load, predict, selections
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from src.utils import augment_image

BASE = Path(__file__).resolve().parent
OUT = BASE.parent / "outputs"
ROOT = BASE / "data/VisA_pytorch/1cls"
DEST = OUT / "final_audit"


def read_rows(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def main():
    limit_cpu_threads(2)
    selected = []
    for category in CATEGORIES:
        key = f"{category}_1shot_seed0"
        baseline_dir = OUT / "baseline" / key
        official = {r["path"]: r for r in read_rows(OUT / "optimization/official" / key / "predictions.csv")}
        candidates = []
        for row in read_rows(baseline_dir / "predictions.csv"):
            path = Path(row["path"])
            rel = f"{path.parent.name}/{path.name}"
            if row["label"] == "0" and row["decision"] == "NG" and official[rel]["decision"] == "OK":
                margin = float(row["score"]) - float(row["threshold"])
                candidates.append((margin, category, rel, row, official[rel]))
        if candidates:
            selected.append(max(candidates, key=lambda r: (r[0], r[2])))
    selected = sorted(selected, key=lambda r: (r[0], r[1]), reverse=True)[:2]
    assert len(selected) == 2
    fig, axes = plt.subplots(2, 3, figsize=(8.6, 5.0), layout="constrained")
    records = []
    for i, (_, category, rel, rgb_row, official) in enumerate(selected):
        _, refs = selections(ROOT, category, 1, 0)
        with Image.open(refs[0]) as image:
            templates = [load(Image.fromarray(arr)) for arr in augment_image(np.asarray(image.convert("RGB")))]
        query = load(ROOT / category / "test" / rel)
        closest = min(range(len(templates)), key=lambda j: float(np.abs(query - templates[j]).mean()))
        match = templates[closest]
        score, amap = predict(query, templates)
        assert abs(score - float(rgb_row["score"])) < 1e-7
        axes[i, 0].imshow(match)
        axes[i, 0].set_title(f"Reference {refs[0].name} / {closest * 45}°")
        axes[i, 1].imshow(query)
        axes[i, 1].set_title(f"{category}: {rel}")
        axes[i, 2].imshow(query)
        handle = axes[i, 2].imshow(amap, cmap="turbo", alpha=.65, vmin=0, vmax=1)
        axes[i, 2].set_title(f"Template NG ({score:.2f} > {float(rgb_row['threshold']):.2f})")
        for ax in axes[i]:
            ax.axis("off")
        records.append({"category": category, "path": rel, "reference": refs[0].name,
                        "rotation": closest * 45, "template_score": score, "template_threshold": float(rgb_row["threshold"]),
                        "official_score": float(official["score"]), "official_threshold": float(official["threshold"])})
    fig.colorbar(handle, ax=axes, shrink=.60, label="Smoothed RGB difference")
    fig.savefig(DEST / "template_false_alarms.png", dpi=190)
    (DEST / "template_false_alarms.json").write_text(json.dumps(records, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
