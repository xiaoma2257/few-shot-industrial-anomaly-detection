"""Persist the numeric banks and calibration of an image-folder detector."""
import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

SCHEMA = 1
PIPELINE = "dinov2_vits14/448/b11+b8/pca10/top1pct/normal-p95/v1"


def file_digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def store_profile(path, banks, metadata):
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps({"schema": SCHEMA, "pipeline": PIPELINE, **metadata}, allow_nan=False)
    # Use a temporary file beside the destination before publishing the complete archive locally.
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
    try:
        with temporary.open("wb") as stream:
            np.savez(stream, late=banks[0], early=banks[1], metadata=np.array(payload))
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def load_profile(path):
    with np.load(path, allow_pickle=False) as archive:
        metadata = json.loads(archive["metadata"].item())
        banks = tuple(archive[key] for key in ("late", "early"))
    if metadata.get("schema") != SCHEMA or metadata.get("pipeline") != PIPELINE:
        raise ValueError("Unsupported detector profile schema or scoring pipeline")
    if metadata.get("backend") not in {"cpu", "cuda"}:
        raise ValueError("Invalid calibration search backend")
    if (banks[0].shape != banks[1].shape or any(
        bank.dtype != np.float32 or bank.ndim != 2 or bank.shape[1] != 384
        or bank.shape[0] == 0 or not np.isfinite(bank).all() for bank in banks
    )):
        raise ValueError("Invalid feature banks")
    scores = list(metadata["calibration_scores"].values())
    if len(scores) != 20 or not np.isfinite(scores).all():
        raise ValueError("Expected twenty finite calibration scores")
    if metadata["threshold"] != float(np.percentile(scores, 95)):
        raise ValueError("Profile threshold disagrees with the saved normal calibration")
    if len(metadata["input_hashes"]) != 20 + len(metadata["references"]):
        raise ValueError("Profile input list is incomplete")
    return banks, metadata
