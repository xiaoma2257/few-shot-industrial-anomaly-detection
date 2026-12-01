"""Pair saved scores and compare maps in the same physical image region."""
import csv
from functools import lru_cache
import json
from pathlib import Path

from benchmark_optimization import limit_cpu_threads
from audit_false_alarm_budget import evaluate as recall_at_budget
from baseline import CATEGORIES, load, selections
import cv2
import matplotlib.pyplot as plt
from exact_metrics import pixel_auroc
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter
from sklearn.metrics import roc_auc_score
from src.post_eval import mean_top1p

BASE = Path(__file__).resolve().parent
OUT = BASE.parent / "outputs"
DEST = OUT / "micro_resolution"
DATA = BASE / "data/VisA_pytorch/1cls"
METHODS = ("official", "fusion")
METRICS = ("image_auc", "pixel_auc", "tiny_pixel_auc", "false_alarm", "miss", "tiny_miss", "tiny_recall_fpr5")


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def uncropped_size(native, edge):
    w, h = native
    return (int(edge * w / h), edge) if w > h else (edge, int(edge * h / w))


@lru_cache(maxsize=32)
def projection(native, low_shape, high_shape):
    lw, lh = uncropped_size(native, 448)
    hw, hh = uncropped_size(native, 672)
    low_h, low_w = np.array(low_shape) * 14
    high_h, high_w = np.array(high_shape) * 14
    assert (low_w, low_h) == (lw - lw % 14, lh - lh % 14)
    assert (high_w, high_h) == (hw - hw % 14, hh - hh % 14)
    # Common pixel centers whose corresponding center in the high raster survives the crop.
    x = (np.arange(low_w, dtype=np.float32) + .5) * (hw / lw)
    y = (np.arange(low_h, dtype=np.float32) + .5) * (hh / lh)
    x = x[x < high_w]
    y = y[y < high_h]
    return np.meshgrid(x / 14 - .5, y / 14 - .5)


def shared_maps(low, high, grid):
    height, width = grid[0].shape
    low_scaled = cv2.resize(low, (low.shape[1] * 14, low.shape[0] * 14))
    high_scaled = cv2.remap(high.astype(np.float32), *grid, cv2.INTER_LINEAR,
                            borderMode=cv2.BORDER_REPLICATE)
    return (gaussian_filter(low_scaled[:height, :width], 4).astype(np.float32),
            gaussian_filter(high_scaled, 4))


def metrics(rows, masks, maps):
    bad = np.array([r["label"] for r in rows], dtype=bool)
    tiny = np.array([r["tiny"] for r in rows], dtype=bool)
    tiny_indices = np.flatnonzero(tiny | ~bad)
    tiny_masks = [masks[i] for i in tiny_indices]
    entry = {}
    for edge in (448, 672):
        scores = np.array([r[f"score_{edge}"] for r in rows])
        flagged = np.array([r[f"ng_{edge}"] for r in rows], dtype=bool)
        entry[edge] = {"image_auc": float(roc_auc_score(bad, scores)),
                       "pixel_auc": float(pixel_auroc(masks, maps[edge])),
                       "tiny_pixel_auc": float(pixel_auroc(tiny_masks, [maps[edge][i] for i in tiny_indices]))
                       if any(mask.any() for mask in tiny_masks) else None,
                       "false_alarm": float(flagged[~bad].mean()),
                       "miss": float((~flagged[bad]).mean()),
                       "tiny_miss": float((~flagged[tiny]).mean()) if tiny.any() else None,
                       "tiny_recall_fpr5": recall_at_budget(scores[~bad], scores[tiny], .05)[2] / tiny.sum()
                       if tiny.any() else None}
    averaged = [(low + high) * .5 for low, high in zip(maps[448], maps[672])]
    averaged_metrics = {
        "pixel_auc": float(pixel_auroc(masks, averaged)),
        "tiny_pixel_auc": float(pixel_auroc(tiny_masks, [averaged[i] for i in tiny_indices]))
        if any(mask.any() for mask in tiny_masks) else None,
    }
    return entry, int(sum(mask.sum() for mask in masks)), averaged_metrics


def plot_cases(cases):
    fig, axes = plt.subplots(len(cases), 5, figsize=(12, 1.65 * len(cases)), layout="constrained")
    # Display-only fixed scale shared across methods, resolutions and cases.
    maximum = .30
    for row, (category, path, image, truth, conditions) in enumerate(cases):
        coords = np.argwhere(truth)
        y0, x0 = np.maximum(coords.min(0) - 22, 0)
        y1, x1 = np.minimum(coords.max(0) + 23, truth.shape)
        section = np.s_[y0:y1, x0:x1]
        for ax in axes[row]:
            ax.imshow(image[section])
            ax.axis("off")
        axes[row, 0].contour(truth[section], levels=[.5], colors=["#49ff69"], linewidths=.9)
        axes[row, 0].set_title(f"{category} {path.split('/')[-1]}\nMask boundary", fontsize=10)
        for col, (method, edge, amap, margin) in enumerate(conditions, 1):
            ax = axes[row, col]
            handle = ax.imshow(amap[section], cmap="turbo", alpha=.65, vmin=0, vmax=maximum)
            ax.contour(truth[section], levels=[.5], colors=["white"], linewidths=.65)
            decision = "NG" if margin > 0 else "OK"
            ax.set_title(f"{method.title()} {edge} · {decision}\nScore − threshold {margin:+.3f}", fontsize=10)
    fig.colorbar(handle, ax=axes, shrink=.53, extend="max", label="Patch distance on shared grid")
    fig.savefig(DEST / "fixed_case_overlays.png", dpi=175)
    plt.close(fig)


def main():
    limit_cpu_threads(4)
    defects = {}
    for category in CATEGORIES:
        for path in (DATA / category / "ground_truth/bad").glob("*.png"):
            with Image.open(path) as image:
                mask = np.asarray(image.convert("L"))
                defects[category, path.stem] = float(np.count_nonzero(mask) / mask.size)
    assert len(defects) == 600 and sum(area <= .001 for area in defects.values()) == 195
    protocol = json.loads((OUT / "micro_resolution_protocol.json").read_text(encoding="utf-8"))
    fixed_keys = [tuple(case) for case in protocol["fixed_cases"]]
    visual, predictions, settings, timing, map_average = {}, [], [], [], []
    for category in CATEGORIES:
        high = {(int(r["seed"]), r["method"], r["path"]): r for r in read_csv(DEST / f"{category}_scores.csv")}
        high_cal = {(r["seed"], r["method"]): r for r in json.loads((DEST / f"{category}_calibration.json").read_text())}
        timing.extend(json.loads((DEST / f"{category}_timing.json").read_text()))
        with np.load(DEST / f"{category}_maps.npz", allow_pickle=False) as high_maps:
            assert len(high_maps.files) == len(high)
            for seed in range(3):
                cal, refs = selections(DATA, category, 1, seed)
                for method in METHODS:
                    low_dir = OUT / "optimization" / method / f"{category}_1shot_seed{seed}"
                    low_meta = json.loads((low_dir / "metrics.json").read_text())
                    record = high_cal[seed, method]
                    assert record["references"] == low_meta["references"] == [p.name for p in refs]
                    assert set(record["calibration_scores"]) == set(low_meta["calibration_scores"]) == {p.name for p in cal}
                    assert abs(record["threshold"] - np.percentile(list(record["calibration_scores"].values()), 95)) < 1e-12
                    low_rows = read_csv(low_dir / "predictions.csv")
                    assert {r["path"] for r in low_rows} == {path for s, m, path in high if (s, m) == (seed, method)}
                    rows, masks, maps = [], [], {448: [], 672: []}
                    for low_row in low_rows:
                        path = low_row["path"]
                        hit = high[seed, method, path]
                        assert float(hit["threshold"]) == record["threshold"]
                        assert int(hit["ng"]) == (float(hit["score"]) > record["threshold"])
                        label = int(low_row["label"])
                        rel = Path(path)
                        area = defects[category, rel.stem] if label else None
                        row = {"category": category, "seed": seed, "method": method, "path": path, "label": label,
                               "mask_area_fraction": area, "tiny": area is not None and area <= .001,
                               "score_448": float(low_row["score"]), "threshold_448": float(low_row["threshold"]),
                               "ng_448": int(low_row["decision"] == "NG"), "score_672": float(hit["score"]),
                               "threshold_672": float(hit["threshold"]), "ng_672": int(hit["ng"])}
                        rows.append(row)
                        img_file = DATA / category / "test" / rel
                        with Image.open(img_file) as image:
                            native = image.size
                        low = np.load(low_dir / f"anomaly_maps/seed={seed}/{category}/test" / rel.with_suffix(".npy"))
                        hmap = high_maps[hit["map"]]
                        assert abs(float(mean_top1p(hmap.ravel().astype(np.float64))) - float(hit["score"])) < 1e-10
                        grid = projection(native, low.shape, hmap.shape)
                        shared = shared_maps(low, hmap, grid)
                        height, width = grid[0].shape
                        truth = (load(DATA / category / "ground_truth" / rel.with_suffix(".png"), mask=True)[:height, :width]
                                 if label else np.zeros((height, width), dtype=bool))
                        masks.append(truth)
                        for edge, amap in zip((448, 672), shared):
                            maps[edge].append(amap)
                        key = (category, path)
                        if seed == 0 and key in fixed_keys:
                            if key not in visual:
                                visual[key] = (category, path, load(img_file)[:height, :width], truth, [])
                            visual[key][4].extend((method, edge, amap, row[f"score_{edge}"] - row[f"threshold_{edge}"])
                                                  for edge, amap in zip((448, 672), shared))
                    result, positive_pixels, average = metrics(rows, masks, maps)
                    for condition, values in (("448", result[448]), ("672", result[672]), ("average", average)):
                        map_average.append({"category": category, "method": method, "seed": seed, "condition": condition,
                                            "pixel_auc": values["pixel_auc"], "tiny_pixel_auc": values["tiny_pixel_auc"]})
                    for edge, values in result.items():
                        settings.append({"category": category, "method": method, "seed": seed, "edge": edge,
                                         "n_images": len(rows), "n_tiny": sum(r["tiny"] for r in rows),
                                         "common_positive_pixels": positive_pixels, **values})
                    predictions.extend(rows)
        print(f"{category} verified", flush=True)
    assert len(predictions) == 960 * 3 * 2 and len(visual) == 5
    summary, transitions = [], []
    primary = json.loads((OUT / "optimization_materials/macro_by_seed.json").read_text(encoding="utf-8")) if (
        OUT / "optimization_materials/macro_by_seed.json").exists() else None
    for method in METHODS:
        for edge in (448, 672):
            block = [r for r in settings if r["method"] == method and r["edge"] == edge]
            item = {"method": method, "edge": edge}
            for metric in METRICS:
                across = [np.mean([r[metric] for r in block if r["seed"] == seed and r[metric] is not None])
                          for seed in range(3)]
                if edge == 448 and metric == "image_auc" and primary is not None:
                    np.testing.assert_allclose(np.array(across) * 100, primary["1"][method]["image_auroc"],
                                               rtol=0, atol=1e-9)
                item[metric] = float(np.mean(across))
                item[f"{metric}_seed_sd"] = float(np.std(across, ddof=1))
            trials = [t for t in timing if t["method"] == method and t["size"] == edge]
            assert len(trials) == len(CATEGORIES) and all(len(t["query_seconds"]) == 5 for t in trials)
            item["mean_ms"] = float(np.mean([v for t in trials for v in t["query_seconds"]]) * 1000)
            item["peak_mib"] = max(t["peak_cuda_allocated_bytes"] for t in trials) / 2**20
            summary.append(item)
        for group, subset in (("tiny", [r for r in predictions if r["method"] == method and r["tiny"]]),
                              ("normal", [r for r in predictions if r["method"] == method and not r["label"]])):
            resolved, introduced = ((0, 1) if group == "tiny" else (1, 0))
            counts = [sum((r["ng_448"], r["ng_672"]) == pattern for r in subset)
                      for pattern in ((resolved, introduced), (introduced, resolved))]
            transitions.append({"method": method, "group": group, "paired_decisions": len(subset),
                                "errors_resolved": counts[0], "errors_introduced": counts[1]})
    case_rows = [r for r in predictions if r["seed"] == 0 and (r["category"], r["path"]) in fixed_keys]
    write_csv(DEST / "paired_predictions.csv", predictions)
    write_csv(DEST / "settings.csv", settings)
    write_csv(DEST / "fixed_cases.csv", case_rows)
    assert len(map_average) == 108
    write_csv(DEST / "pixel_scale_average.csv", map_average)
    (DEST / "summary.json").write_text(json.dumps({"macro": summary, "transitions": transitions}, indent=2), encoding="utf-8")
    plot_cases([visual[key] for key in fixed_keys])
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
