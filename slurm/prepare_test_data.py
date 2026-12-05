"""Verify the two official relational test archives and unpack them in scratch."""
import argparse
import hashlib
import json
import tarfile
from pathlib import Path, PurePosixPath

import numpy as np

CAMERAS = ("overhead", "wrist_left", "wrist_right")
ARCHIVES = ("data-rel_test.tar.gz", "cache-rel_test.tar.gz")


def prepare(root):
    root = root.resolve()
    ready = root / "logs/test-data-ready.json"
    ready.parent.mkdir(exist_ok=True)
    ready.unlink(missing_ok=True)
    manifest = {x["file"]: x for x in json.loads(
        (root / "openarm_isaac/ARTIFACTS.json").read_text())}
    verified = {}
    for name in ARCHIVES:
        path = root / name
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if path.stat().st_size != manifest[name]["bytes"] or digest != manifest[name]["sha256"]:
            raise ValueError(f"Size or SHA-256 mismatch: {name}")
        verified[name] = digest
        print(f"OK {name}", flush=True)
    prefix = "openarm_isaac/data/rel_test"
    for name in ARCHIVES:
        with tarfile.open(root / name, "r:gz") as archive:
            members = archive.getmembers()
            for member in members:
                clean = str(PurePosixPath(member.name))
                allowed = clean == prefix or clean.startswith(prefix + "/")
                ancestor = member.isdir() and prefix.startswith(clean + "/")
                if (not (allowed or ancestor) or ".." in PurePosixPath(member.name).parts
                        or not (member.isfile() or member.isdir())):
                    raise ValueError(f"Unexpected archive entry: {member.name}")
            archive.extractall(root, members=members, filter="data")
        print(f"EXTRACTED {name}", flush=True)
    data = root / prefix
    records = [json.loads(x) for x in (data / "index.jsonl").read_text().splitlines() if x.strip()]
    meta = json.loads((data / "tokens_pool2/meta.json").read_text())
    val_meta = json.loads((root / "openarm_isaac/data/rel_val/tokens_pool2/meta.json").read_text())
    if len(records) != 300 or len(meta["frames"]) != 3:
        raise ValueError("Expected 300 test pairs and three cached frames")
    for field in ("dim", "frames", "encoder"):
        if meta.get(field) != val_meta.get(field):
            raise ValueError(f"Test/validation metadata differ: {field}")
    grids = {}
    for camera in CAMERAS:
        grid = meta["cams"][camera]["grid"]
        if grid != val_meta["cams"][camera]["grid"]:
            raise ValueError(f"Test/validation grid mismatch: {camera}")
        grids[camera] = grid
        for kind, shape in (("patch", (300, 3, grid * grid, meta["dim"])),
                            ("cls", (300, 3, meta["dim"]))):
            array = np.load(data / "tokens_pool2" / f"{camera}_{kind}.npy", mmap_mode="r")
            try:
                if array.shape != shape or array.dtype != np.float16:
                    raise ValueError(f"Unexpected shape/dtype: {camera}_{kind}")
            finally:
                array._mmap.close()
    result = {"status": "ready", "verified_archives": verified, "pairs": 300,
              "dim": meta["dim"], "grids": grids,
              "index_sha256": hashlib.sha256((data / "index.jsonl").read_bytes()).hexdigest()}
    staged = ready.with_suffix(".json.tmp")
    staged.write_text(json.dumps(result, indent=2))
    staged.replace(ready)
    print(f"TEST_DATA_READY {ready}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[1])
    prepare(parser.parse_args().project_root)
