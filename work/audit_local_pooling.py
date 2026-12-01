"""Test fixed local pooling while holding the anomaly maps constant."""
import csv
import json
from pathlib import Path

from benchmark_optimization import limit_cpu_threads
from audit_false_alarm_budget import evaluate
from audit_paired_scale import write_csv
from bootstrap_paired_scale import REPLICATES, recall
from baseline import CATEGORIES, selections
from run_cached_experiments import bank_for, infer, COMPONENTS
import numpy as np
from sklearn.metrics import roc_auc_score

BASE = Path(__file__).resolve().parent
OUT = BASE.parent / "outputs"
ROOT = BASE / "data/VisA_pytorch/1cls"
LATE, EARLY = BASE / "feature_cache", BASE / "feature_cache_block8"
RULES = ("top1pct", "peak", "local2x2")


def local_score(patch):
    return float((patch[:-1, :-1] + patch[1:, :-1] + patch[:-1, 1:] + patch[1:, 1:]).max() / 4)


def bootstrap(predictions, macro):
    rng = np.random.default_rng(3201)
    draws, category_effect = [], {}
    for cat in CATEGORIES:
        rows = [r for r in predictions if r["category"] == cat]
        lookup = {(r["rule"], r["seed"], r["path"]): r["score"] for r in rows}
        groups = [sorted({r["path"] for r in rows if r[key] == value})
                  for key, value in (("label", "0"), ("tiny", "True"))]
        normal, tiny = [np.array([[[[lookup[rule, seed, path] for path in paths] for seed in range(3)]
                                  for rule in RULES]]) for paths in groups]
        n, t = (len(paths) for paths in groups)
        paired = recall(normal, tiny, rng.integers(n, size=(REPLICATES, n)), rng.integers(t, size=(REPLICATES, t)))[0]
        draws.append(paired[2] - paired[0])
        actual = recall(normal, tiny, np.arange(n)[None, :], np.arange(t)[None, :])[0, :, 0]
        category_effect[cat] = float(actual[2] - actual[0])
    observed = macro[2]["recall_fpr5"] - macro[0]["recall_fpr5"]
    assert abs(observed - np.mean(list(category_effect.values()))) < 1e-12
    return {"contrast": "local2x2 minus top1pct at empirical 5 percent FPR", "replicates": REPLICATES,
            "seed": 3201, "observed": observed,
            "percentile_range_95": np.quantile(np.mean(draws, axis=0), [.025, .975]).tolist(),
            "by_category": category_effect,
            "leave_one_category_out": {cat: float(np.mean([d for c, d in category_effect.items() if c != cat]))
                                       for cat in CATEGORIES}}


def main():
    limit_cpu_threads(4)
    out = OUT / "local_pooling"
    out.mkdir(exist_ok=True)
    entries = json.loads((LATE / "manifest.json").read_text())["entries"]
    grids = {(r["category"], Path(r["source"]).stem): tuple(r["grid"])
             for r in entries if r["group"] == "calibration"}
    with (OUT / "micro_resolution/paired_predictions.csv").open(newline="", encoding="utf-8") as stream:
        prior = [r for r in csv.DictReader(stream) if r["method"] == "fusion"]
    fixed = json.loads((OUT / "micro_resolution_protocol.json").read_text())["fixed_cases"]
    fixed = {tuple(r) for r in fixed}
    settings, predictions, calibrations = [], [], []
    for cat in CATEGORIES:
        for seed in range(3):
            rows = [r for r in prior if r["category"] == cat and int(r["seed"]) == seed]
            folder = OUT / "optimization/fusion" / f"{cat}_1shot_seed{seed}"
            meta = json.loads((folder / "metrics.json").read_text())
            cal, refs = selections(ROOT, cat, 1, seed)
            assert [r.name for r in refs] == meta["references"]
            banks = tuple(bank_for(cache, cat, refs)[0] for cache in (LATE, EARLY))
            np.random.seed(seed)
            COMPONENTS.clear()
            training = []
            for image in cal:
                score, patch = infer(LATE, EARLY, cat, "calibration", image, grids[cat, image.stem], banks, .5)
                assert abs(score - meta["calibration_scores"][image.name]) < 2e-5
                training.append([score, float(patch.max()), local_score(patch)])
            cuts = np.percentile(training, 95, axis=0)
            assert abs(cuts[0] - meta["threshold"]) < 2e-5
            calibrations.append({"category": cat, "seed": seed, "files": [p.name for p in cal],
                                 "rules": RULES, "scores": training, "thresholds": cuts.tolist()})
            score_rows = []
            for row in rows:
                rel = Path(row["path"]).with_suffix(".npy")
                patch = np.load(folder / f"anomaly_maps/seed={seed}/{cat}/test" / rel, allow_pickle=False)
                score_rows.append([float(row["score_448"]), float(patch.max()), local_score(patch)])
            bad = np.array([r["label"] == "1" for r in rows])
            tiny = np.array([r["tiny"] == "True" for r in rows])
            for name, scores, cut in zip(RULES, np.array(score_rows).T, cuts):
                ng = scores > cut
                settings.append({"category": cat, "seed": seed, "rule": name,
                                 "image_auc": float(roc_auc_score(bad, scores)),
                                 "normal_fpr": float(ng[~bad].mean()),
                                 "tiny_miss": float((~ng[tiny]).mean()),
                                 "recall_fpr5": float(evaluate(scores[~bad], scores[tiny], .05)[2] / tiny.sum())})
                predictions.extend({"category": cat, "seed": seed, "rule": name, "path": row["path"],
                                    "label": row["label"], "tiny": row["tiny"], "score": score,
                                    "threshold": cut, "ng": int(flag)}
                                   for row, score, flag in zip(rows, scores, ng))
        print(f"{cat} verified", flush=True)
    assert len(settings) == 54 and len(predictions) == 8640
    macro = []
    for rule in RULES:
        row = {"rule": rule}
        for metric in ("image_auc", "normal_fpr", "tiny_miss", "recall_fpr5"):
            seeds = [np.mean([r[metric] for r in settings if r["rule"] == rule and r["seed"] == s])
                     for s in range(3)]
            row[metric] = float(np.mean(seeds))
            row[metric + "_seed_sd"] = float(np.std(seeds, ddof=1))
        macro.append(row)
    cases = [r for r in predictions if r["seed"] == 0 and (r["category"], r["path"]) in fixed]
    assert len(cases) == 15
    for name, data in (("settings", settings), ("predictions", predictions), ("fixed_cases", cases)):
        write_csv(out / f"{name}.csv", data)
    (out / "calibration.json").write_text(json.dumps(calibrations, indent=2), encoding="utf-8")
    (out / "summary.json").write_text(json.dumps(macro, indent=2), encoding="utf-8")
    (out / "bootstrap.json").write_text(json.dumps(bootstrap(predictions, macro), indent=2), encoding="utf-8")
    print(json.dumps(macro, indent=2))


if __name__ == "__main__":
    main()
