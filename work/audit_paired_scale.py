"""Compare fixed two-scale image scores with each individual resolution."""
import csv
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score
from audit_false_alarm_budget import evaluate

OUT = Path(__file__).resolve().parent.parent / "outputs"
SOURCE = OUT / "micro_resolution"
CONDITIONS = ("448", "672", "average")


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    dest = OUT / "paired_scale"
    dest.mkdir(exist_ok=True)
    with (SOURCE / "paired_predictions.csv").open(encoding="utf-8") as stream:
        samples = list(csv.DictReader(stream))
    fixed = {tuple(case) for case in json.loads((OUT / "micro_resolution_protocol.json").read_text())["fixed_cases"]}
    categories = sorted({r["category"] for r in samples})
    results, cases, predictions = [], [], []
    for category in categories:
        high = {(r["method"], r["seed"]): r for r in
                json.loads((SOURCE / f"{category}_calibration.json").read_text())}
        for method in ("official", "fusion"):
            for seed in range(3):
                settings = [r for r in samples if (r["category"], r["method"], int(r["seed"])) == (category, method, seed)]
                low = json.loads((OUT / "optimization" / method / f"{category}_1shot_seed{seed}" / "metrics.json").read_text())
                hi = high[method, seed]
                cal_low, cal_high = low["calibration_scores"], hi["calibration_scores"]
                assert low["references"] == hi["references"] and set(cal_low) == set(cal_high) and len(cal_low) == 20
                thresholds = (low["threshold"], hi["threshold"],
                              float(np.percentile([(cal_low[name] + cal_high[name]) / 2 for name in cal_low], 95)))
                y = np.array([r["label"] == "1" for r in settings])
                tiny = np.array([r["tiny"] == "True" for r in settings])
                score_low, score_high = (np.array([float(r[f"score_{edge}"]) for r in settings]) for edge in (448, 672))
                for condition, scores, threshold in zip(CONDITIONS, (score_low, score_high, (score_low + score_high) / 2), thresholds):
                    decision = scores > threshold
                    normal = scores[~y]
                    results.append({
                        "category": category, "method": method, "seed": seed, "condition": condition,
                        "n_test": len(y), "n_tiny": int(tiny.sum()), "image_auc": float(roc_auc_score(y, scores)),
                        "false_alarm": float(decision[~y].mean()), "tiny_miss": float((~decision[tiny]).mean()),
                        "tiny_recall_fpr5": float(evaluate(normal, scores[tiny], .05)[2] / tiny.sum())})
                    for sample, score, ng in zip(settings, scores, decision):
                        entry = {"category": category, "method": method, "seed": seed, "condition": condition,
                                 "path": sample["path"], "label": sample["label"], "tiny": sample["tiny"],
                                 "score": score, "threshold": threshold, "ng": int(ng)}
                        predictions.append(entry)
                        if seed == 0 and (category, sample["path"]) in fixed:
                            cases.append(entry)
    assert len(categories) == 6 and len(results) == 108 and len(cases) == 30 and len(predictions) == 17280
    prior = json.loads((SOURCE / "summary.json").read_text())["macro"]
    metrics = ("image_auc", "false_alarm", "tiny_miss", "tiny_recall_fpr5")
    summary = []
    for method in ("official", "fusion"):
        for condition in CONDITIONS:
            block = [r for r in results if (r["method"], r["condition"]) == (method, condition)]
            item = {"method": method, "condition": condition}
            for metric in metrics:
                seeds = [np.mean([r[metric] for r in block if r["seed"] == seed]) for seed in range(3)]
                item[metric] = float(np.mean(seeds))
                item[f"{metric}_seed_sd"] = float(np.std(seeds, ddof=1))
                if condition != "average":
                    old = next(r for r in prior if str(r["edge"]) == condition and r["method"] == method)
                    assert abs(old[metric] - item[metric]) < 1e-12
            summary.append(item)
    write_csv(dest / "settings.csv", results)
    write_csv(dest / "fixed_cases.csv", cases)
    write_csv(dest / "predictions.csv", predictions)
    (dest / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
