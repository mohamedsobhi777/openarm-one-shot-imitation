"""Verify and unpack the relational training data uploaded to the project root."""
import argparse
import hashlib
import json
import os
import shutil
import tarfile
import tempfile
from pathlib import Path

import numpy as np


TRAIN_CACHE_PARTS = (
    "cache-rel_train.tar.gz.part-000",
    "cache-rel_train.tar.gz.part-001",
)
VALIDATION_ARCHIVES = ("data-rel_val.tar.gz", "cache-rel_val.tar.gz")
CAMERAS = ("overhead", "wrist_left", "wrist_right")


def prepare(root: Path):
    root = root.resolve()
    log_dir = root / "logs"
    log_dir.mkdir(exist_ok=True)
    ready = log_dir / "train-data-ready.json"
    ready.unlink(missing_ok=True)
    manifest = json.loads((root / "openarm_isaac/ARTIFACTS.json").read_text())
    expected = {entry["file"]: entry for entry in manifest}
    verified = {}
    # Validate every upload before changing the extracted dataset.
    for name in ("data-rel_train.tar.gz", *TRAIN_CACHE_PARTS, *VALIDATION_ARCHIVES):
        archive = root / name
        with archive.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if archive.stat().st_size != expected[name]["bytes"] or digest != expected[name]["sha256"]:
            raise ValueError(f"File size or SHA-256 mismatch: {name}")
        verified[name] = digest
        print(f"OK {name}", flush=True)
    merged = root / "cache-rel_train.tar.gz"
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=root, prefix=".cache-rel_train-", delete=False) as stream:
            temporary = Path(stream.name)
            for name in TRAIN_CACHE_PARTS:
                with (root / name).open("rb") as part:
                    shutil.copyfileobj(part, stream, length=16 * 1024 * 1024)
        # Validate the complete compressed tar before replacing an earlier merged copy.
        with tarfile.open(temporary, "r:gz") as archive:
            for member in archive:
                if member.isfile():
                    with archive.extractfile(member) as stream:
                        while stream.read(16 * 1024 * 1024):
                            pass
        os.replace(temporary, merged)
        temporary = None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    print("MERGED cache-rel_train.tar.gz", flush=True)
    for name in ("data-rel_train.tar.gz", merged.name, *VALIDATION_ARCHIVES):
        with tarfile.open(root / name, "r:gz") as archive:
            archive.extractall(root, filter="data")
        print(f"EXTRACTED {name}", flush=True)
    splits = {}
    for split in ("rel_train", "rel_val"):
        data = root / "openarm_isaac/data" / split
        records = [json.loads(line) for line in (data / "index.jsonl").read_text().splitlines() if line.strip()]
        meta = json.loads((data / "tokens_pool2/meta.json").read_text())
        count, frames, dimension = len(records), len(meta["frames"]), meta["dim"]
        if not count or frames != 3 or meta["cams"]["overhead"]["grid"] != 16:
            raise ValueError(f"Unexpected sample count or frame/grid layout in {split}")
        grids = {}
        for camera in CAMERAS:
            grid = meta["cams"][camera]["grid"]
            grids[camera] = grid
            for kind, shape in (("patch", (count, frames, grid * grid, dimension)),
                                ("cls", (count, frames, dimension))):
                values = np.load(data / "tokens_pool2" / f"{camera}_{kind}.npy", mmap_mode="r")
                if values.shape != shape or values.dtype != np.float16:
                    raise ValueError(f"Unexpected token shape or dtype: {split}/{camera}_{kind}")
        splits[split] = {"pairs": count, "dim": dimension, "frames": frames,
                         "grids": grids, "encoder": meta.get("encoder")}
        print(f"DATA_OK {split}: {splits[split]}", flush=True)
    train, validation = splits["rel_train"], splits["rel_val"]
    for field in ("dim", "frames", "grids", "encoder"):
        if train[field] != validation[field]:
            raise ValueError(f"Training/validation metadata disagree on {field}")
    result = {"status": "ready", "verified_archives": verified, "splits": splits}
    staged = ready.with_suffix(".json.tmp")
    staged.write_text(json.dumps(result, indent=2))
    staged.replace(ready)
    print(f"TRAIN_DATA_READY {ready}", flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    prepare(args.project_root)


if __name__ == "__main__":
    main()
