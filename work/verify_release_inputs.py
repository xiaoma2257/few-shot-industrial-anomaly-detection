"""Check pinned source revisions, checkpoint bytes and the exact six-class split."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess

BASE = Path(__file__).resolve().parent
PINS = {
    "AnomalyDINO":"dd35b0f1f6ff6146d196fe4efd3457a58ebcb1e0",
    "spot-diff":"2a692ab575001cbde74d402d897a7286086c6199",
}
CATEGORIES = {"candle","capsules","cashew","chewinggum","fryum","pipe_fryum"}


def inventory(csv_path, data):
    expected = {cat:set() for cat in CATEGORIES}
    test = {cat:0 for cat in CATEGORIES}
    with csv_path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            category, split, label = row["object"], row["split"], row["label"]
            if category not in expected:
                continue
            expected[category].add(Path(split, "good" if label=="normal" else "bad", Path(row["image"]).name))
            if split=="test":
                test[category] += 1
            if row["mask"]:
                expected[category].add(Path("ground_truth","bad",Path(row["mask"]).name))
    for cat, files in expected.items():
        actual = {p.relative_to(data/cat) for folder in ("train","test","ground_truth")
                  for p in (data/cat/folder).rglob("*") if p.is_file()}
        if files != actual:
            raise ValueError(f"{cat}: {len(files-actual)} missing and {len(actual-files)} extra files")
    return {cat:{"expected_files":len(expected[cat]),"test_images":test[cat]} for cat in sorted(CATEGORIES)}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,default=BASE/"data/VisA_pytorch/1cls")
    args=p.parse_args()
    for folder, expected in PINS.items():
        actual=subprocess.check_output(["git","-C",str(BASE/folder),"rev-parse","HEAD"],text=True).strip()
        if actual!=expected:
            raise ValueError(f"{folder} source revision does not match the release")
    weights=Path(os.environ.get("TORCH_HOME", str(BASE/"cache/torch")))/"hub/checkpoints/dinov2_vits14_pretrain.pth"
    expected=json.loads((BASE/"source_hashes.json").read_text())["cache/torch/hub/checkpoints/dinov2_vits14_pretrain.pth"]
    with weights.open("rb") as stream:
        actual=hashlib.file_digest(stream,"sha256").hexdigest()
    if actual!=expected:
        raise ValueError("DINOv2 checkpoint SHA-256 mismatch")
    counts=inventory(BASE/"spot-diff/split_csv/1cls.csv",args.data)
    print(json.dumps({"source_revisions":PINS,"checkpoint_sha256":actual,"split":counts,
                      "test_images":sum(r["test_images"] for r in counts.values())},indent=2))


if __name__=="__main__":
    main()
