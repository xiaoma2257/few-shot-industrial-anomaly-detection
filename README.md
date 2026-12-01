# Few-shot industrial anomaly inspection

This project compares RGB template difference, official AnomalyDINO, and equal-weight fusion of nearest-normal patch distances from DINOv2 blocks 8 and 11. Experiments use six VisA categories, 1/2/4/8 normal references, and seeds 0/1/2. Model weights are frozen. Reference selection and bank construction replace task-specific training.

## Reproduce on Windows

Run the commands from the extracted repository root. The tested environment uses Python 3.12, a CUDA-capable NVIDIA GPU and driver, Git, and tar.

    python -m venv work/.venv
    $py = "./work/.venv/Scripts/python.exe"
    & $py -m pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu126
    & $py -m pip install -r work/requirements-course.txt
    git clone https://github.com/dammsi/AnomalyDINO.git work/AnomalyDINO
    git -C work/AnomalyDINO checkout dd35b0f1f6ff6146d196fe4efd3457a58ebcb1e0
    git clone https://github.com/amazon-science/spot-diff.git work/spot-diff
    git -C work/spot-diff checkout 2a692ab575001cbde74d402d897a7286086c6199
    & $py work/configure_official.py
    & $py work/download_visa.py
    & $py work/continue_data.py

The data script extracts the archive and calls the published 1cls preparation script. The first DINO command loads the upstream DINOv2 code and downloads the ViT-S/14 checkpoint into work/cache/torch. Expected archive and checkpoint hashes are in work/source_hashes.json. Exact installed package versions are in work/environment-lock.txt.

The archive is checked against its recorded SHA-256 before extraction. After fetching DINOv2 weights, verify the two source commits, checkpoint bytes, and exact six-category file inventory against the upstream split:

    & $py work/verify_release_inputs.py

## Experiments

    & $py work/run_stage.py baseline
    & $py work/run_stage.py anomalydino
    & $py work/cache_features.py
    & $py work/cache_early_features.py
    & $py work/run_cached_experiments.py --methods official fusion early --shots 1
    & $py work/run_cached_experiments.py --methods official fusion --shots 2 4 8
    & $py work/run_baseline_multishot.py
    & $py work/benchmark_optimization.py
    & $py work/benchmark_template.py

The cached workflow uses the same continuous patch distances as the upstream detector. The direct course harness also accepts --shot, --seed, and --categories to rerun individual upstream configurations. Preserve substantial disk space for raw maps and frozen features.

Run the baseline region postprocessor on any completed template configuration:

    & $py work/template_regions.py outputs/baseline/cashew_1shot_seed0 outputs/template_regions

This exports masks using the existing calibration threshold and fixed opening and closing. Image and pixel AUROC still use continuous scores. Six-category macro results, a representative fusion overlay, and the paired efficiency results are under evidence/.

## Microdefect and template diagnostics

After completing the 448 experiments, run the fixed one-shot resolution comparison and generate the evidence tables and overlays:

    & $py work/evaluate_micro_resolution.py
    & $py work/evaluate_micro_resolution.py --verify-official
    & $py work/summarize_micro_resolution.py
    & $py work/audit_paired_scale.py
    & $py work/bootstrap_paired_scale.py
    & $py work/audit_local_pooling.py
    & $py work/audit_template_false_alarms.py

The resolution study runs all 960 test images, three reference seeds and separate normal-only thresholds. Its protocol is in outputs/micro_resolution_protocol.json. A run produces raw 672 patch maps, paired predictions, common-geometry pixel metrics and held-out timing. The primary reproduction and comparison use 448 throughout.

The paired-scale diagnostic averages the two raw image scores and calibrates the average with matched normal filenames. The bootstrap shares resampled images across conditions and recomputes the empirical false-alarm cutoff. The resolution summarizer separately compares equal-weight heatmap averages after projection to the common crop. See outputs/paired_scale_protocol.json and outputs/pixel_scale_protocol.json.

The local pooling diagnostic compares three image scoring rules on identical 448 maps. It rebuilds the calibration scores using the two feature caches and compares fixed thresholds and a common retrospective false-alarm budget. See outputs/local_pooling_protocol.json.

## Demo

After generating the frozen feature banks and an optimized evaluation setting, run:

    & $py work/demo_optimized.py --image work/data/VisA_pytorch/1cls/cashew/test/bad/000.JPG --category cashew --method fusion --shot 1 --seed 0

The script accepts a query image without a label or mask and writes its score, threshold, decision, and pixel heatmap. Replace the input path with a product photo for the selected category. The standalone demo archive contains a short walkthrough and genuine OK and NG outputs.

The optional `--search cuda` argument uses exhaustive float32 cosine search with a tiled GPU matrix multiplication. The default `--search cpu` uses exact FAISS and is the backend for the course results. CUDA search keeps both feature banks in GPU memory in fusion mode. Reproducing the comparison requires the full stored CPU fusion predictions and raw patch maps:

    & $py work/validate_cuda_search.py check
    & $py work/validate_cuda_search.py benchmark

The benchmark compares backends on the same held-out normal training images with warmed, resident indexes. Its latency excludes model loading and bank construction.

Use `--search cuda --cuda-tile 2048` for a smaller temporary search buffer. The default CUDA tile is 8192, which gave the lowest mean latency in the paired tile sweep. The survey uses held-out normal training images, and 2048-tile parity is separately checked against the saved CPU output for every 8-shot setting.

    & $py work/benchmark_cuda_tiles.py
    & $py work/validate_cuda_search.py check --tile 2048 --shots 8
    & $py work/failure_diagnostics.py
    & $py work/audit_false_alarm_budget.py
    & $py work/paired_decision_audit.py

The false-alarm budget analysis reads test-set ROC behavior after evaluation. It uses test normals to find retrospective operating points and does not supply thresholds to the demo.

### Inspect a new product from image folders

The folder-based entry point builds both banks from supplied defect-free images and calibrates the threshold from a separate folder of normal images. It requires the Python/CUDA environment, upstream detector source and DINOv2 weights. It can run without VisA split preparation, frozen-feature caches or experiment output files.

    & $py work/demo_from_images.py --references example/references --calibration example/calibration --image example/queries/006.JPG example/queries/000.JPG --out inspection

Extract `project2_folder_demo_example.zip` into `example/` for the two verified VisA queries. For a new product, use 1, 2, 4 or 8 normal reference images and exactly 20 distinct normal calibration images captured under representative conditions. Use separate query images. The app checks decoded pixel duplicates between groups. The default search uses exact CPU FAISS with GPU feature extraction. `--search cuda` uses the optional CUDA exhaustive search. Outputs include one raw heatmap and overlay per query and a JSON file with the score, threshold and decision.

Add `--save-profile inspection/detector.npz` to the folder command to save both banks and the calibration. On later calls, reuse the same detector and inspect new queries without reprocessing the 20 calibration images:

    & $py work/demo_from_images.py --load-profile inspection/detector.npz --image example/queries/000.JPG --out inspection_replay

The profile keeps the original seed, threshold, search backend and checkpoint hash. Reloading checks those fields and rejects an exact decoded-pixel match to a fitting image. Keep detector profiles local because they contain feature vectors derived from the normal images. Refit when the product or image collection conditions change.

### Pooling diagnostic

The main model uses the top-one-percent mean. The exploratory maximum-pooling comparison is reproducible after generating the complete fusion results and failure records:

    & $py work/evaluate_peak_pooling.py

The candidate uses the same raw fusion patch maps and independently calibrates its threshold on the same 20 normal images per setting. The selected benchmark cases had already been inspected, so this comparison is exploratory.

## Sources

- AnomalyDINO, Damm et al., WACV 2025. https://github.com/dammsi/AnomalyDINO
- DINOv2, Oquab et al., TMLR 2024. https://github.com/facebookresearch/dinov2
- VisA, Zou et al., ECCV 2022. https://github.com/amazon-science/spot-diff

The upstream detector's Apache license is included. Representative VisA-derived imagery is attributed to Zou et al. and distributed under CC BY 4.0. The dataset and model weights are retrieved from their official sources.
