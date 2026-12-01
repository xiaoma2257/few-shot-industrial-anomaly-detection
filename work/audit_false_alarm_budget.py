"""Retrospective sensitivity at equal false-alarm budgets, with ties kept intact."""
import csv
import json
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent.parent / "outputs"
DEST = OUT / "iteration_evidence"
BUCKETS = ("all", "area_le_0.1pct")
LIMITS = (0.01, 0.05, 0.10)


def evaluate(normal, defects, limit):
    # The normal scores determine the largest admissible strict-threshold
    # decision set. A tie crossing the budget is excluded as a group.
    false_positive_cap = int(np.floor(len(normal) * limit + 1e-10))
    threshold = np.sort(normal)[::-1][false_positive_cap]
    false_alarms = int(np.sum(normal > threshold))
    assert false_alarms <= false_positive_cap
    return threshold, false_alarms, int(np.sum(defects > threshold))


def main():
    with (OUT / "final_audit/failure_records.csv").open(encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    grouped = {}
    for row in rows:
        if row["method"] in {"official", "fusion"}:
            key = tuple(row[k] for k in ("method", "category", "shot", "seed"))
            grouped.setdefault(key, []).append(row)
    results = []
    for (method, category, shot, seed), samples in sorted(grouped.items()):
        normal = np.array([float(r["score"]) for r in samples if r["kind"] == "good"])
        for bucket in BUCKETS:
            defects = np.array([float(r["score"]) for r in samples
                                if r["kind"] == "bad" and (bucket == "all" or r["size_group"] == bucket)])
            if not len(defects):
                continue
            for budget in LIMITS:
                threshold, fp, tp = evaluate(normal, defects, budget)
                results.append({"method": method, "category": category, "shot": int(shot), "seed": int(seed),
                                "bucket": bucket, "fpr_budget": budget, "n_normal": len(normal),
                                "n_defect": len(defects), "fpr": fp/len(normal), "recall": tp/len(defects),
                                "retrospective_threshold": float(threshold)})
    summary = []
    for shot in (1, 2, 4, 8):
        for bucket in BUCKETS:
            for budget in LIMITS:
                series = {}
                for method in ("official", "fusion"):
                    by_seed = []
                    for seed in range(3):
                        matches = [r for r in results if (r["method"], r["shot"], r["seed"], r["bucket"], r["fpr_budget"])
                                   == (method, shot, seed, bucket, budget)]
                        by_seed.append(float(np.mean([r["recall"] for r in matches])))
                    series[method] = by_seed
                delta = np.array(series["fusion"]) - series["official"]
                summary.append({"shot": shot, "bucket": bucket, "budget": budget, "official": float(np.mean(series["official"])),
                                "fusion": float(np.mean(series["fusion"])), "delta": float(delta.mean()),
                                "paired_delta_sample_std": float(delta.std(ddof=1))})
    assert len(grouped) == 144
    (DEST / "fixed_fpr_diagnostic.json").write_text(json.dumps({
        "scope": "Retrospective empirical ROC diagnostic using test normal scores, never used by the deployed system.",
        "aggregation": "Recall macro averaged over represented categories within seed, then across seeds.",
        "precision": "At 1 percent, categories with fewer than 100 normals permit zero false positives.",
        "summary": summary, "rows": results}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
