"""Compare optional CUDA search with stored CPU evaluation and benchmark live inference."""
import argparse
import csv
import json
from pathlib import Path
import time

from benchmark_optimization import bank_for, get_model, limit_cpu_threads, query, torch
from baseline import CATEGORIES, selections
from cuda_exact_search import CudaExactIndex
from run_cached_experiments import infer, COMPONENTS
from sklearn.metrics import roc_auc_score
import numpy as np

BASE = Path(__file__).resolve().parent
OUT = BASE.parent / "outputs"
DATA = BASE / "data/VisA_pytorch/1cls"
LATE = BASE / "feature_cache"
EARLY = BASE / "feature_cache_block8"
RESULT = OUT / "iteration_evidence"
TOL = 2e-5


def banks(category, shot, seed):
    calibration, refs = selections(DATA, category, shot, seed)
    return calibration, (bank_for(LATE, category, refs)[0], bank_for(EARLY, category, refs)[0])


def check(tile=8192, shots=(1, 2, 4, 8)):
    metadata = json.loads((LATE / "manifest.json").read_text())
    grids = {(r["category"], r["group"], Path(r["source"]).stem): tuple(r["grid"]) for r in metadata["entries"]}
    results = []
    for shot in shots:
        for seed in range(3):
            for cat in CATEGORIES:
                cal, cpu = banks(cat, shot, seed)
                gpu = tuple(CudaExactIndex(index, chunk_size=tile) for index in cpu)
                folder = OUT / "optimization/fusion" / f"{cat}_{shot}shot_seed{seed}"
                metrics = json.loads((folder / "metrics.json").read_text())
                threshold = metrics["threshold"]
                COMPONENTS.clear()
                np.random.seed(seed)
                calibration_scores = [infer(LATE, EARLY, cat, "calibration", p,
                    grids[cat, "calibration", p.stem], gpu, .5)[0] for p in cal]
                threshold_error = abs(float(np.percentile(calibration_scores, 95)) - threshold)
                np.random.seed(seed)
                with (folder / "predictions.csv").open(encoding="utf-8") as f:
                    rows = list(csv.DictReader(f))
                scores, errors = [], []
                maximum_patch_error = 0.
                changed = 0
                for row in rows:
                    path = Path(row["path"])
                    group = "test_" + path.parent.name
                    score, grid = infer(LATE, EARLY, cat, group, path, grids[cat, group, path.stem], gpu, .5)
                    raw = folder / f"anomaly_maps/seed={seed}/{cat}/test" / path.with_suffix(".npy")
                    maximum_patch_error = max(maximum_patch_error, float(np.max(np.abs(grid - np.load(raw)))))
                    scores.append(score)
                    errors.append(abs(score - float(row["score"])))
                    changed += (score > threshold) != (row["decision"] == "NG")
                assert max(max(errors), maximum_patch_error, threshold_error) < TOL, (cat, shot, seed, max(errors), maximum_patch_error)
                auc = roc_auc_score([int(row["label"]) for row in rows], scores)
                results.append({"category": cat, "shot": shot, "seed": seed, "images": len(rows),
                    "max_score_error": max(errors), "max_patch_error": maximum_patch_error,
                    "calibrated_threshold_error": threshold_error, "changed_decisions": changed,
                    "image_auroc_delta": auc - metrics["image_auroc"]})
                del gpu, cpu
            print(f"Parity validated for all categories at {shot}-shot seed {seed}", flush=True)
    assert len(results) == 18 * len(shots) and sum(r["images"] for r in results) == 2880 * len(shots)
    name = "cuda_search_parity.json" if tile == 8192 and len(shots) == 4 else f"cuda_search_{tile}tile_{'-'.join(map(str,shots))}shots_parity.json"
    (RESULT / name).write_text(json.dumps(results, indent=2), encoding="utf-8")


def benchmark():
    model = get_model("dinov2_vits14", "cuda", smaller_edge_size=448)
    previous = json.loads((OUT / "optimization/uncached_benchmark.json").read_text())
    records = []
    for group in previous["records"]:
        if group["method"] != "fusion":
            continue
        cat, shot = group["category"], group["shot"]
        _, cpu = banks(cat, shot, 0)
        gpu = tuple(CudaExactIndex(index) for index in cpu)
        cuda_bank_bytes = sum(index.bank.numel() * index.bank.element_size() for index in gpu)
        indexes = {"cpu": cpu, "cuda": gpu}
        paths = [DATA / p for p in group["paths"]]
        # Each model call includes decoding, CUDA backbone, PCA, search and heatmap.
        for backend in indexes:
            for _ in range(5):
                query(model, paths[0], indexes[backend], "fusion")
        for n, path in enumerate(paths):
            timings = {}
            outputs = {}
            peaks = {}
            order = ["cpu", "cuda"] if n % 2 == 0 else ["cuda", "cpu"]
            for backend in order:
                np.random.seed(0)
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                started = time.perf_counter()
                outputs[backend] = query(model, path, indexes[backend], "fusion")
                torch.cuda.synchronize()
                timings[backend] = (time.perf_counter() - started) * 1000
                peaks[backend] = torch.cuda.max_memory_allocated() - (cuda_bank_bytes if backend == "cpu" else 0)
            assert abs(outputs["cpu"][0] - outputs["cuda"][0]) < TOL
            assert np.max(np.abs(outputs["cpu"][1] - outputs["cuda"][1])) < TOL
            records.append({"category": cat, "shot": shot, "image": str(path.relative_to(DATA)),
                "cpu_ms": timings["cpu"], "cuda_ms": timings["cuda"],
                "cpu_search_gpu_allocated_bytes": peaks["cpu"], "cuda_search_gpu_allocated_bytes": peaks["cuda"],
                "cuda_bank_bytes": cuda_bank_bytes})
        del gpu, cpu, indexes
        print(f"Benchmarked {cat} {shot}-shot", flush=True)
    assert len(records) == 120
    summary = {}
    for shot in [1, 8]:
        group = [row for row in records if row["shot"] == shot]
        summary[shot] = {backend: float(np.mean([row[backend + "_ms"] for row in group])) for backend in ["cpu", "cuda"]}
    result = {"device": torch.cuda.get_device_name(), "input_short_edge":448, "cpu_threads":4,
        "warmup_per_backend_and_group":5, "query_scope":"Decode through final score and heatmap, weights loaded and indexes resident",
        "memory_scope":"Peak PyTorch allocations. CPU-search estimate subtracts unused resident CUDA bank to reflect the paired timing process.",
        "rows": records, "mean_ms": summary}
    (RESULT / "cuda_search_benchmark.json").write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=["check", "benchmark"])
    parser.add_argument("--tile", type=int, choices=[2048,8192], default=8192)
    parser.add_argument("--shots", type=int, choices=[1,2,4,8], nargs="+", default=[1,2,4,8])
    args = parser.parse_args()
    RESULT.mkdir(exist_ok=True)
    limit_cpu_threads(4)
    torch.set_float32_matmul_precision("highest")
    if args.phase == "check":
        check(args.tile, args.shots)
    else:
        benchmark()
