"""Fit a normal-only fusion detector from image folders and inspect a query."""
import argparse
import hashlib
import json
from pathlib import Path

from benchmark_optimization import faiss, get_model, limit_cpu_threads, query, torch
from src.utils import augment_image
from baseline import load
from cuda_exact_search import CudaExactIndex
from fusion_profile import file_digest, load_profile, store_profile
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def images(directory):
    return sorted(p for p in directory.iterdir() if p.is_file() and p.suffix.lower() in EXTENSIONS)


def ensure_disjoint(references, calibration, queries):
    groups = {}
    for name, paths in [("reference",references),("calibration",calibration),("query",queries)]:
        for path in paths:
            # Detect duplicated decoded pixels even with different filenames or metadata.
            digest = image_digest(path)
            previous = groups.setdefault(digest,(name,path))
            if previous != (name,path):
                raise ValueError(f"Duplicate image pixels in {previous[0]} and {name}: {previous[1]} and {path}")
    return {digest: name for digest,(name,_) in groups.items() if name!="query"}


def image_digest(path):
    with Image.open(path) as image:
        data = np.asarray(image.convert("RGB"))
    return hashlib.sha256(str(data.shape).encode("ascii") + data.tobytes()).hexdigest()


def fit(model, references):
    blocks = ([],[])
    with torch.inference_mode():
        for path in references:
            with Image.open(path) as image:
                rgb = np.asarray(image.convert("RGB"))
            for rotated in augment_image(rgb):
                tensor, _ = model.prepare_image(Image.fromarray(rotated))
                outputs = model.model.get_intermediate_layers(tensor.unsqueeze(0).to("cuda"), n=[8,11])
                for store, output in zip(blocks, reversed(outputs)):
                    store.append(output[0].float().cpu().numpy())
    banks = []
    for features in blocks:
        vectors = np.concatenate(features,axis=0)
        faiss.normalize_L2(vectors)
        banks.append(vectors)
    return banks


def build_indexes(banks, backend):
    indexes = []
    for vectors in banks:
        index = faiss.IndexFlatL2(vectors.shape[1])
        index.add(vectors)
        indexes.append(CudaExactIndex(index) if backend=="cuda" else index)
    return indexes


def save(path, dest, score, threshold, heatmap):
    x = load(path)
    decision = "NG" if score > threshold else "OK"
    np.save(dest/"heatmap.npy",heatmap)
    fig, (left,right) = plt.subplots(1,2,figsize=(10,4),layout="constrained")
    left.imshow(x)
    left.set_title("Input")
    right.imshow(x)
    colored = right.imshow(heatmap,alpha=.65,cmap="turbo",vmin=0,vmax=.5)
    right.set_title(f"{decision} | score {score:.4f} | threshold {threshold:.4f}")
    for ax in (left,right):
        ax.axis("off")
    fig.colorbar(colored,ax=right,fraction=.046)
    fig.savefig(dest/"inspection.png",dpi=160)
    plt.close(fig)
    return decision


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--references",type=Path)
    parser.add_argument("--calibration",type=Path)
    parser.add_argument("--save-profile",type=Path)
    parser.add_argument("--load-profile",type=Path)
    parser.add_argument("--image",required=True,type=Path,nargs="+")
    parser.add_argument("--out",required=True,type=Path)
    parser.add_argument("--search",choices=["cpu","cuda"])
    parser.add_argument("--seed",type=int)
    args=parser.parse_args()
    if args.load_profile:
        if any(x is not None for x in (args.references,args.calibration,args.save_profile,args.search,args.seed)):
            parser.error("A saved profile supplies the references, calibration, search backend and seed.")
        banks, result = load_profile(args.load_profile)
        for path in args.image:
            if image_digest(path) in result["input_hashes"]:
                parser.error(f"Duplicate image pixels: query repeats a fitting input: {path}")
        backend, seed = result["backend"], result["seed"]
    else:
        if args.references is None or args.calibration is None:
            parser.error("Supply --references and --calibration, or use --load-profile.")
        refs, calibration = images(args.references), images(args.calibration)
        if len(refs) not in {1,2,4,8} or len(calibration) != 20:
            parser.error("Use 1, 2, 4, or 8 normal reference images and exactly 20 separate normal calibration images.")
        input_hashes = ensure_disjoint(refs,calibration,args.image)
        backend, seed = args.search or "cpu", args.seed if args.seed is not None else 0
    limit_cpu_threads(4)
    torch.set_float32_matmul_precision("highest")
    torch.manual_seed(seed)
    model=get_model("dinov2_vits14","cuda",smaller_edge_size=448)
    if args.save_profile or args.load_profile:
        checkpoint=Path(torch.hub.get_dir())/"checkpoints/dinov2_vits14_pretrain.pth"
        weight_hash=file_digest(checkpoint)
    if args.load_profile:
        if weight_hash != result.pop("weights_sha256"):
            raise ValueError("Detector profile was calibrated with a different model checkpoint")
        indexes=build_indexes(banks,backend)
        result.pop("input_hashes")
        result.pop("schema")
        result.pop("pipeline")
    else:
        banks=fit(model,refs)
        indexes=build_indexes(banks,backend)
        np.random.seed(seed)
        normal=[query(model,path,indexes,"fusion")[0] for path in calibration]
        result={"threshold":float(np.percentile(normal,95)), "references":[p.name for p in refs],
                "calibration_scores":dict(zip((p.name for p in calibration),normal)), "backend":backend,"seed":seed}
        if args.save_profile:
            store_profile(args.save_profile,banks,{**result,"input_hashes":input_hashes,"weights_sha256":weight_hash})
    del banks
    threshold=result["threshold"]
    args.out.mkdir(parents=True,exist_ok=True)
    np.random.seed(seed)
    results=[]
    for i,path in enumerate(args.image):
        dest=args.out/f"{i+1:02d}_{path.stem}"
        dest.mkdir(exist_ok=True)
        score,heatmap=query(model,path,indexes,"fusion")
        results.append({"image":path.name,"score":score,"decision":save(path,dest,score,threshold,heatmap),
                        "heatmap":str((dest/"heatmap.npy").relative_to(args.out))})
    result["results"]=results
    (args.out/"results.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(json.dumps(result))


if __name__=="__main__":
    main()
