"""Isolate one predeclared pooling change using saved heatmaps and normal-only calibration."""
import csv
import json
from pathlib import Path

from benchmark_optimization import limit_cpu_threads
from baseline import CATEGORIES, selections
from run_cached_experiments import bank_for, infer, COMPONENTS
import numpy as np
from sklearn.metrics import roc_auc_score

BASE = Path(__file__).resolve().parent
OUT = BASE.parent / "outputs"
DATA = BASE / "data/VisA_pytorch/1cls"
LATE = BASE / "feature_cache"
EARLY = BASE / "feature_cache_block8"
DEST = OUT / "peak_pooling_evidence"


def main():
    limit_cpu_threads(4)
    DEST.mkdir(exist_ok=True)
    grids = {(r["category"], Path(r["source"]).stem): tuple(r["grid"])
             for r in json.loads((LATE/"manifest.json").read_text())["entries"] if r["group"]=="calibration"}
    with (OUT/"final_audit/failure_records.csv").open(encoding="utf-8-sig") as stream:
        small = {(r["category"], r["filename"]) for r in csv.DictReader(stream)
                 if r["kind"]=="bad" and r["size_group"]=="area_le_0.1pct"}
    fixed = json.loads((OUT/"optimization_materials/fixed_case_results.json").read_text())
    cases = {(r["category"],r["path"]) for r in fixed}
    summaries, predictions, hard_cases = [], [], []
    for shot in (1,2,4,8):
        for seed in range(3):
            for category in CATEGORIES:
                calibration, refs = selections(DATA,category,shot,seed)
                banks = (bank_for(LATE,category,refs)[0], bank_for(EARLY,category,refs)[0])
                folder = OUT/"optimization/fusion"/f"{category}_{shot}shot_seed{seed}"
                meta = json.loads((folder/"metrics.json").read_text())
                COMPONENTS.clear()
                np.random.seed(seed)
                maxima = []
                for image in calibration:
                    score, patch = infer(LATE,EARLY,category,"calibration",image,
                                         grids[category,image.stem],banks,.5)
                    assert abs(score-meta["calibration_scores"][image.name]) < 2e-5
                    maxima.append(float(patch.max()))
                threshold = float(np.percentile(maxima,95))
                with (folder/"predictions.csv").open() as stream:
                    rows = list(csv.DictReader(stream))
                true, original, peak, tiny = [], [], [], []
                for row in rows:
                    name = row["path"]
                    p = Path(name)
                    patch = np.load(folder/f"anomaly_maps/seed={seed}/{category}/test"/p.with_suffix(".npy"))
                    score = float(patch.max())
                    label = int(row["label"])
                    is_tiny = label == 1 and (category,p.name) in small
                    case = {"category":category,"shot":shot,"seed":seed,"path":name,"label":label,
                            "tiny":is_tiny,"control_score":float(row["score"]),"control_threshold":meta["threshold"],
                            "peak_score":score,"peak_threshold":threshold,
                            "control_ng":row["decision"]=="NG","peak_ng":score>threshold}
                    predictions.append(case)
                    if shot==1 and seed==0 and (category,name) in cases:
                        hard_cases.append(case)
                    true.append(label)
                    original.append(float(row["score"]))
                    peak.append(score)
                    tiny.append(is_tiny)
                true = np.array(true,dtype=bool)
                tiny = np.array(tiny)
                for method,scores,cut in [("control",original,meta["threshold"]),("maximum",peak,threshold)]:
                    scores = np.array(scores)
                    flagged = scores > cut
                    summaries.append({"category":category,"shot":shot,"seed":seed,"method":method,
                        "auroc":roc_auc_score(true,scores),"false_alarm_rate":float(flagged[~true].mean()),
                        "miss_rate":float((~flagged[true]).mean()),
                        "tiny_miss_rate":float((~flagged[tiny]).mean()) if tiny.any() else None})
            print(f"{shot}-shot, seed {seed} validated",flush=True)
    assert len(predictions)==11520 and len(hard_cases)==5 and len(summaries)==144
    with (DEST/"predictions.csv").open("w",encoding="utf-8",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(predictions[0]))
        writer.writeheader()
        writer.writerows(predictions)
    macro=[]
    for shot in (1,2,4,8):
        for method in ("control","maximum"):
            rows=[r for r in summaries if r["shot"]==shot and r["method"]==method]
            entry={"shot":shot,"method":method}
            for metric in ("auroc","false_alarm_rate","miss_rate","tiny_miss_rate"):
                per_seed=[np.mean([r[metric] for r in rows if r["seed"]==seed and r[metric] is not None]) for seed in range(3)]
                entry[metric]=float(np.mean(per_seed))
                entry[metric+"_sd"]=float(np.std(per_seed,ddof=1))
            macro.append(entry)
    (DEST/"peak_pooling_results.json").write_text(json.dumps({"macro":macro,"settings":summaries,
        "fixed_cases":hard_cases},indent=2),encoding="utf-8")


if __name__=="__main__":
    main()
