"""Run the fixed higher-resolution sensitivity study with exact scoring."""
import argparse
import csv
import json
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
import time
from types import SimpleNamespace

from benchmark_optimization import get_model, torch, faiss, limit_cpu_threads, query
import numpy as np
from PIL import Image
from baseline import CATEGORIES, selections
from run_cached_experiments import bank_for
from src.backbones import DINOv2Wrapper
from src.detection import run_anomaly_detection
from src.post_eval import mean_top1p
from src.utils import augment_image, list_images

BASE = Path(__file__).resolve().parent
ROOT = BASE / "data/VisA_pytorch/1cls"
DEST = BASE.parent / "outputs/micro_resolution"
LAYERS = [8, 11]
METHODS = ("official", "fusion")


def features(model, image):
    tensor, grid = model.prepare_image(image)
    with torch.inference_mode():
        batch = tensor.unsqueeze(0).to("cuda")
        blocks = model.model.get_intermediate_layers(batch, n=LAYERS)
    return [block[0].float().cpu().numpy() for block in blocks], grid


def high_bank(model, path):
    with Image.open(path) as image:
        variants = augment_image(np.asarray(image.convert("RGB")))
    pairs = [features(model, variant)[0] for variant in variants]
    indexes = []
    for block in zip(*pairs):
        data = np.concatenate(block)
        faiss.normalize_L2(data)
        index = faiss.IndexFlatL2(data.shape[1])
        index.add(data)
        indexes.append(index)
    return indexes[::-1]  # final block, then early block


def score_group(model, paths, banks):
    rng_states = {seed: np.random.RandomState(seed).get_state() for seed in banks}
    series = {seed: {method: {} for method in METHODS} for seed in banks}
    for path in paths:
        (early, late), grid = features(model, str(path))
        for seed, indexes in banks.items():
            np.random.set_state(rng_states[seed])
            mask = DINOv2Wrapper.compute_background_mask(
                SimpleNamespace(layers=None), late, grid, threshold=10, masking_type=True
            )
            rng_states[seed] = np.random.get_state()
            selected = (late[mask].copy(), early[mask].copy())
            for vectors in selected:
                if vectors.size:
                    faiss.normalize_L2(vectors)
            last, shallow = [index.search(vectors, 1)[0].ravel() / 2
                             for index, vectors in zip(indexes, selected)]
            for method, distances in zip(METHODS, (last, .5 * last + .5 * shallow)):
                patch = np.zeros(mask.size)
                patch[mask] = distances
                series[seed][method][path] = (float(mean_top1p(patch)), patch.reshape(grid))
        done = len(series[0]["official"])
        if done % 50 == 0:
            print(f"{path.parts[-4]}: {done}/{len(paths)} queries scored", flush=True)
    return series


def write_results(category, selections_by_seed, calibrations, results):
    metadata, maps, rows = [], {}, []
    for seed in selections_by_seed:
        calibration_paths, refs = selections_by_seed[seed]
        for method in METHODS:
            calibration = {p.name: score for p, (score, _) in calibrations[seed][method].items()}
            threshold = float(np.percentile(list(calibration.values()), 95))
            metadata.append({"seed": seed, "method": method, "threshold": threshold,
                             "calibration_scores": calibration, "references": [p.name for p in refs]})
            assert set(calibration) == {p.name for p in calibration_paths}
            for path, (score, patch) in results[seed][method].items():
                name = f"{path.parent.name}/{path.name}"
                key = f"seed{seed}_{method}_{path.parent.name}_{path.stem}"
                maps[key] = patch.astype(np.float32)
                rows.append({"seed": seed, "method": method, "path": name, "score": score,
                             "threshold": threshold, "ng": int(score > threshold), "map": key})
    np.savez_compressed(DEST / f"{category}_maps.npz", **maps)
    with (DEST / f"{category}_scores.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (DEST / f"{category}_calibration.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")


def benchmark(model, category, high, low):
    paths = [ROOT / category / "train/good" / name
             for name in list_images(ROOT / category / "train/good")[44:49]]
    trials = [(size, method, indexes) for size, indexes in ((448, low), (672, high))
              for method in METHODS]
    times = {(size, method): [] for size, method, _ in trials}
    peaks = {(size, method): 0 for size, method, _ in trials}
    for size, method, indexes in trials:
        model.smaller_edge_size = size
        model.transform = model._dino_transform()
        for _ in range(2):
            query(model, paths[0], indexes, method)
    for i, path in enumerate(paths):
        for size, method, indexes in trials[i:] + trials[:i]:
            model.smaller_edge_size = size
            model.transform = model._dino_transform()
            np.random.seed(0)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            query(model, path, indexes, method)
            torch.cuda.synchronize()
            key = (size, method)
            times[key].append(time.perf_counter() - start)
            peaks[key] = max(peaks[key], torch.cuda.max_memory_allocated())
    model.smaller_edge_size = 672
    model.transform = model._dino_transform()
    report = [{"size": size, "method": method, "query_seconds": times[size, method],
               "peak_cuda_allocated_bytes": peaks[size, method], "files": [p.name for p in paths]}
              for size, method, _ in trials]
    (DEST / f"{category}_timing.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


def main():
    limit_cpu_threads(4)
    DEST.mkdir(exist_ok=True)
    model = get_model("dinov2_vits14", "cuda", smaller_edge_size=672)
    (DEST / "device.txt").write_text(torch.cuda.get_device_name(0), encoding="utf-8")
    for category in CATEGORIES:
        timing_file = DEST / f"{category}_timing.json"
        if timing_file.is_file():
            continue
        chosen = {seed: selections(ROOT, category, 1, seed) for seed in range(3)}
        banks = {seed: high_bank(model, refs[0]) for seed, (_, refs) in chosen.items()}
        if not (DEST / f"{category}_calibration.json").is_file():
            calibration = score_group(model, chosen[0][0], banks)
            tests = [ROOT / category / "test" / kind / name for kind in ("bad", "good")
                     for name in list_images(ROOT / category / "test" / kind)]
            results = score_group(model, tests, banks)
            write_results(category, chosen, calibration, results)
        reference = chosen[0][1]
        low = [bank_for(BASE / cache, category, reference)[0]
               for cache in ("feature_cache", "feature_cache_block8")]
        benchmark(model, category, banks[0], low)
        print(f"{category} complete", flush=True)


def verify_official():
    """Replay the prefix of a category with the upstream 672 detector."""
    limit_cpu_threads(4)
    category, seed = "candle", 2
    sample = ROOT / category
    model = get_model("dinov2_vits14", "cuda", smaller_edge_size=672)
    images = list_images(sample / "test/bad")[:10]
    with TemporaryDirectory(dir=BASE) as tmp:
        folder = Path(tmp)
        view = folder / category
        for sub, names in (("train/good", list_images(sample / "train/good")[:23]), ("test/bad", images),
                           ("test/good", [])):
            (view / sub).mkdir(parents=True)
            for name in names:
                copyfile(sample / sub / name, view / sub / name)
        np.random.seed(seed)
        scores, _, _ = run_anomaly_detection(
            model, category, str(folder), 1, {category: ["bad"]}, str(folder / "replayed"),
            masking=True, rotation=True, faiss_on_cpu=True, seed=seed,
        )
        with (DEST / f"{category}_scores.csv").open(encoding="utf-8", newline="") as stream:
            rows = {r["path"]: r for r in csv.DictReader(stream)
                    if int(r["seed"]) == seed and r["method"] == "official"}
        max_score_diff = max(abs(float(rows[path]["score"]) - score) for path, score in scores.items())
        replay_maps = folder / f"replayed/anomaly_maps/seed={seed}/{category}/test"
        with np.load(DEST / f"{category}_maps.npz", allow_pickle=False) as maps:
            max_map_diff = max(float(np.max(np.abs(np.load(replay_maps / Path(path).with_suffix(".npy"))
                                                    - maps[rows[path]["map"]])))
                               for path in scores)
    assert len(scores) == len(images) == 10 and max_score_diff < 2e-5 and max_map_diff < 2e-5
    verification = {"category": category, "seed": seed, "resolution": 672, "images": images,
                    "max_abs_score_difference": max_score_diff, "max_abs_patch_difference": max_map_diff}
    (DEST / "upstream_parity.json").write_text(json.dumps(verification, indent=2), encoding="utf-8")
    print(json.dumps(verification), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify-official", action="store_true")
    args = parser.parse_args()
    if args.verify_official:
        verify_official()
    else:
        main()
