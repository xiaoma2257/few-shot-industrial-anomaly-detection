import json
from pathlib import Path
import zipfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BASE = Path(__file__).resolve().parent
OUT = BASE.parent / "outputs"
DEST = OUT / "iteration_evidence"


def read(name):
    return json.loads((DEST / name).read_text(encoding="utf-8"))


parity = read("cuda_search_parity.json")
benchmark = read("cuda_search_benchmark.json")
decisions = read("paired_decisions.json")
assert len(parity) == 72
assert sum(row["images"] for row in parity) == 11520
assert len(benchmark["rows"]) == 120
assert sum(row["n"] for row in decisions["rows"]) == 11520

speed = {}
for shot in ["1", "8"]:
    group = [row for row in benchmark["rows"] if row["shot"] == int(shot)]
    assert len(group) == 60
    cpu = np.array([row["cpu_ms"] for row in group])
    cuda = np.array([row["cuda_ms"] for row in group])
    speed[shot] = {
        "cpu_mean_ms": float(cpu.mean()), "cuda_mean_ms": float(cuda.mean()),
        "cpu_median_ms": float(np.median(cpu)), "cuda_median_ms": float(np.median(cuda)),
        "ratio_of_average_latency": float(cpu.mean() / cuda.mean()),
        "peak_gpu_allocated_cpu_search_mib": max(row["cpu_search_gpu_allocated_bytes"] for row in group) / 2**20,
        "peak_gpu_allocated_cuda_search_mib": max(row["cuda_search_gpu_allocated_bytes"] for row in group) / 2**20,
    }

summary = {
    "cuda_parity": {
        "settings": len(parity), "test_predictions": sum(row["images"] for row in parity),
        "changed_decisions_using_cpu_threshold": sum(row["changed_decisions"] for row in parity),
        "max_score_error": max(row["max_score_error"] for row in parity),
        "max_raw_patch_error": max(row["max_patch_error"] for row in parity),
        "max_calibrated_threshold_error": max(row["calibrated_threshold_error"] for row in parity),
        "max_absolute_image_auroc_delta": max(abs(row["image_auroc_delta"]) for row in parity),
    },
    "latency":speed, "latency_scope":benchmark["query_scope"],
    "device":benchmark["device"], "memory_scope":benchmark["memory_scope"],
    "paired_small_defect_decisions":[row for row in decisions["rows"] if row["group"]=="area_le_0.1pct"],
    "remaining": ["Author identity and public repository URL were deferred by the user.",
                  "Final Canvas deadline remains unconfirmed.",
                  "The five original microdefect examples are still missed at the stored threshold."]
}
(DEST / "iteration_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

fig, (left, right) = plt.subplots(1, 2, figsize=(10.8, 4.1), layout="constrained")
colors = ["#246680", "#c46528"]
for offset, backend, color in zip([-.18, .18], ["cpu", "cuda"], colors):
    values = [speed[shot][backend + "_mean_ms"] for shot in ["1", "8"]]
    bars = left.bar(np.arange(2) + offset, values, width=.34, label=backend.upper() + " search", color=color)
    left.bar_label(bars, fmt="%.1f", fontsize=9, padding=3)
left.set_xticks([0,1], ["1-shot", "8-shot"])
left.set_ylabel("Mean query latency (ms)")
left.set_ylim(0, max(s["cpu_mean_ms"] for s in speed.values()) * 1.2)
left.set_title("Same fusion model, paired inputs")
left.legend(frameon=False)

small = summary["paired_small_defect_decisions"]
for offset, key, desc, color in zip([-.18,.18], ["corrected","regressed"], ["Miss corrected", "New miss"], colors):
    right.bar(np.arange(4)+offset, [row[key] for row in small], width=.34, label=desc, color=color)
right.set_xticks(range(4), [f"{row['shot']}-shot" for row in small])
right.set_ylabel("Image and seed pairs")
right.set_title("Fusion vs. official | defect area ≤ 0.1%")
right.legend(frameon=False)
for axis in (left, right):
    axis.set_axisbelow(True)
    axis.grid(axis="y", alpha=.20)
    axis.spines[["right", "top"]].set_visible(False)
fig.savefig(DEST / "latency_and_small_defect_decisions.png", dpi=190)
plt.close(fig)

archive = OUT / "project2_iteration_evidence.zip"
with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as bundle:
    for path in sorted(DEST.glob("*.*")):
        if path.is_file():
            bundle.write(path, path.name)
with zipfile.ZipFile(archive) as bundle:
    assert bundle.testzip() is None
print(json.dumps(summary, indent=2))
