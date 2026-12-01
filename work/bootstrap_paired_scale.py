"""Quantify sensitivity to evaluation images with a paired, stratified bootstrap."""
import csv
import json
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent.parent / "outputs/paired_scale"
METHODS = ("official", "fusion")
CONDITIONS = ("448", "672", "average")
REPLICATES = 5000


def score_block(records, category, label):
    paths = sorted({r["path"] for r in records if r["category"] == category
                    and (r["label"] == "0" if label == "normal" else r["tiny"] == "True")})
    lookup = {(r["method"], r["condition"], int(r["seed"]), r["path"]): float(r["score"])
              for r in records if r["category"] == category}
    return np.array([[[[lookup[method, condition, seed, path] for path in paths] for seed in range(3)]
                      for condition in CONDITIONS] for method in METHODS])


def recall(normals, tiny, normal_indices, tiny_indices):
    # The next largest normal score is the strict bound. Ties at the cutoff are excluded.
    normal_count = normals.shape[-1]
    kth = normal_count - 1 - normal_count // 20
    cutoff = np.partition(normals[..., normal_indices], kth, axis=-1)[..., kth]
    return (tiny[..., tiny_indices] > cutoff[..., None]).mean(axis=-1).mean(axis=2)


def main():
    with (OUT / "predictions.csv").open(encoding="utf-8", newline="") as stream:
        records = list(csv.DictReader(stream))
    categories = sorted({r["category"] for r in records})
    assert len(categories) == 6
    rng = np.random.default_rng(3201)
    points, draws, supports = [], [], {}
    for category in categories:
        normals = score_block(records, category, "normal")
        tiny = score_block(records, category, "tiny")
        n, t = normals.shape[-1], tiny.shape[-1]
        supports[category] = {"normal": n, "tiny": t}
        normal_indices = rng.integers(n, size=(REPLICATES, n))
        tiny_indices = rng.integers(t, size=(REPLICATES, t))
        points.append(recall(normals, tiny, np.arange(n)[None, :], np.arange(t)[None, :])[..., 0])
        draws.append(recall(normals, tiny, normal_indices, tiny_indices))
    point = np.mean(points, axis=0)
    sampled = np.mean(draws, axis=0)
    archived = json.loads((OUT / "summary.json").read_text())
    expected = np.array([[next(r["tiny_recall_fpr5"] for r in archived
                              if r["method"] == method and r["condition"] == condition)
                          for condition in CONDITIONS] for method in METHODS])
    np.testing.assert_allclose(point, expected, atol=1e-12, rtol=0)
    assert sum(v["tiny"] for v in supports.values()) == 195
    comparisons = [
        ("official_average_minus_448", (0, 2), (0, 0)),
        ("fusion_average_minus_448", (1, 2), (1, 0)),
        ("fusion_average_minus_672", (1, 2), (1, 1)),
        ("fusion_minus_official_at_average", (1, 2), (0, 2)),
    ]
    entries = []
    for label, a, b in comparisons:
        delta = sampled[a] - sampled[b]
        per_category = {category: float(values[a] - values[b]) for category, values in zip(categories, points)}
        omit_one = {category: float(np.mean([v for c, v in per_category.items() if c != category]))
                    for category in categories}
        entries.append({"contrast": label, "observed": float(point[a] - point[b]),
                        "bootstrap_percentiles_95": np.quantile(delta, [.025, .975]).tolist(),
                        "by_category": per_category, "leave_one_category_out": omit_one})
    report = {"replicates": REPLICATES, "rng_seed": 3201, "supports": supports, "contrasts": entries,
              "scope": "Resample normal and tiny images separately within category. Each draw is shared across every condition and seed. Recompute the empirical 5% false-alarm cutoff. The six categories and reference seeds are fixed; these intervals describe sensitivity to observed test images, not generalization to new categories."}
    (OUT / "bootstrap.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
