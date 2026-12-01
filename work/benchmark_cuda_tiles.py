"""Compare exact CUDA tile sizes using only held-out normal images."""
import json
from pathlib import Path
import time

from benchmark_optimization import bank_for, get_model, limit_cpu_threads, query, torch
from baseline import selections
from cuda_exact_search import CudaExactIndex
import numpy as np

BASE = Path(__file__).resolve().parent
OUT = BASE.parent / "outputs"
DATA = BASE / "data/VisA_pytorch/1cls"
TILES = (1024, 2048, 4096, 8192, 16384)


def main():
    limit_cpu_threads(4)
    torch.set_float32_matmul_precision("highest")
    model = get_model("dinov2_vits14", "cuda", smaller_edge_size=448)
    benchmark = json.loads((OUT / "iteration_evidence/cuda_search_benchmark.json").read_text())
    cases = {}
    for row in benchmark["rows"]:
        if row["shot"] == 8:
            cases.setdefault(row["category"], []).append(DATA / row["image"])
    results = []
    for category, images in cases.items():
        _, refs = selections(DATA, category, 8, 0)
        indexes = [CudaExactIndex(bank_for(BASE / folder, category, refs)[0])
                   for folder in ("feature_cache", "feature_cache_block8")]
        for tile in TILES:
            for index in indexes:
                index.chunk_size = tile
            for _ in range(4):
                query(model, images[0], indexes, "fusion")
        for i, path in enumerate(images):
            measured = []
            for j in range(len(TILES)):
                tile = TILES[(i+j) % len(TILES)]
                for index in indexes:
                    index.chunk_size = tile
                np.random.seed(0)
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                start = time.perf_counter()
                score, heatmap = query(model, path, indexes, "fusion")
                torch.cuda.synchronize()
                measured.append((tile, score, heatmap, 1000 * (time.perf_counter()-start), torch.cuda.max_memory_allocated()))
            _, reference, raw_map, _, _ = next(m for m in measured if m[0] == 8192)
            for tile, score, heatmap, ms, gpu_bytes in measured:
                error = max(abs(score-reference), float(np.max(np.abs(heatmap-raw_map))))
                assert error < 2e-5
                results.append({"category":category, "image":str(path.relative_to(DATA)), "tile":tile,
                                "latency_ms":ms,"gpu_allocated_bytes":gpu_bytes,"max_error_vs_8192":error})
        print(f"{category}: {len(images)} normal images checked", flush=True)
    summary = []
    for tile in TILES:
        rows = [r for r in results if r["tile"] == tile]
        assert len(rows) == 60
        summary.append({"tile":tile, "mean_ms":float(np.mean([r["latency_ms"] for r in rows])),
            "median_ms":float(np.median([r["latency_ms"] for r in rows])),
            "peak_allocated_mib":max(r["gpu_allocated_bytes"] for r in rows)/2**20,
            "maximum_numeric_error":max(r["max_error_vs_8192"] for r in rows)})
    (OUT / "iteration_evidence/cuda_tile_benchmark.json").write_text(json.dumps({
        "scope":"8-shot seed 0, 60 held-out normal training images, rotating condition order",
        "timing":"image decode through heatmap generation with indexes loaded",
        "summary":summary,"rows":results},indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
