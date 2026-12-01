"""Verify the new operating-point analysis, tile benchmark and live demo."""
import csv
import json
from pathlib import Path
import numpy as np

from audit_false_alarm_budget import evaluate

OUT = Path(__file__).resolve().parent.parent / "outputs"
DEST = OUT / "iteration_evidence"


def read(name):
    return json.loads((DEST / name).read_text(encoding="utf-8"))


# In this tie the 20% budget permits one false alarm. Both tied normal
# images must be excluded, and defects equal to the threshold remain OK.
assert evaluate(np.array([3, 3, 2, 1, 0]), np.array([4, 3, 1]), .2) == (3, 0, 1)
fpr = read("fixed_fpr_diagnostic.json")
assert len(fpr["summary"]) == 24 and len(fpr["rows"]) == 864
assert all(0 <= r["fpr"] <= r["fpr_budget"] + 1e-12 and 0 <= r["recall"] <= 1 for r in fpr["rows"])
tiles = read("cuda_tile_benchmark.json")
assert len(tiles["rows"]) == 300 and len(tiles["summary"]) == 5
assert max(row["max_error_vs_8192"] for row in tiles["rows"]) < 2e-5
base = read("cuda_search_parity.json")
alt = read("cuda_search_2048tile_8shots_parity.json")
assert len(base) == 72 and len(alt) == 18
assert sum(r["images"] for r in base) == 11520 and sum(r["images"] for r in alt) == 2880
assert all(r["changed_decisions"] == 0 and abs(r["image_auroc_delta"]) < 1e-12 for r in base + alt)
demo = read("fusion_cashew_8shot_seed0_bad_000.json")
with (OUT / "optimization/fusion/cashew_8shot_seed0/predictions.csv").open(encoding="utf-8") as stream:
    cpu = next(row for row in csv.DictReader(stream) if row["path"] == "bad/000.JPG")
assert demo["cuda_tile"] == 2048 and demo["decision"] == cpu["decision"]
assert abs(demo["score"] - float(cpu["score"])) < 2e-5
heatmap = np.load(DEST / "fusion_cashew_8shot_seed0_bad_000_map.npy")
assert heatmap.ndim == 2 and np.isfinite(heatmap).all()
result = {
    "reference_cuda_8192": {"settings":len(base),"predictions":11520,"changed_decisions":0},
    "low_memory_cuda_2048": {"settings":len(alt),"predictions":2880,"changed_decisions":0,
                            "max_patch_error":max(r["max_patch_error"] for r in alt)},
    "same_input_tile_benchmark": tiles["summary"],
    "fixed_fpr_budget_checks": len(fpr["rows"]),
    "fixed_fpr_recall": fpr["summary"],
    "live_demo_cpu_score_error": abs(demo["score"] - float(cpu["score"])),
    "live_demo_heatmap_shape": list(heatmap.shape),
}
(DEST / "iteration_v2_validation.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
print("Verified 90 backend settings, 864 operating-point rows and the live low-memory demo.")
