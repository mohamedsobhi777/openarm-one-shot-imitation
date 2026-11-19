"""Language-Table (Google, real xArm pushing blocks, fixed RGB camera) as an external demonstration source.

TFRecord + tf.train.Example are decoded with a small protobuf reader (no TensorFlow). Each record is one episode:
steps/observation/{rgb (JPEG per step), instruction (512 UTF-8 codes per step), effector_translation (2 per step)}, ...

  python3 -I lt_scan.py index   <shard.tfrecord> [--out <index.jsonl>]     # one line per episode: offset, steps, text
  python3 -I lt_scan.py filter  <index.jsonl>                              # relational instructions (gap K) + counts
  python3 -I lt_scan.py extract <shard.tfrecord> <index.jsonl> <k> <out_dir>  # first/last frame, all frames, effector
Run with -I and keep this script outside the data folder (downloaded data is untrusted).
"""
import json, re, struct, sys
from collections import Counter
from pathlib import Path

import numpy as np


def varint(b, i):
    r = s = 0
    while True:
        c = b[i]; i += 1
        r |= (c & 0x7F) << s; s += 7
        if c < 0x80:
            return r, i


def fields(b):
    """Yield (field_number, wire_type, value) of one protobuf message (value = int or memoryview)."""
    i, n = 0, len(b)
    while i < n:
        key, i = varint(b, i)
        f, w = key >> 3, key & 7
        if w == 0:
            v, i = varint(b, i)
        elif w == 2:
            ln, i = varint(b, i); v = b[i:i + ln]; i += ln
        elif w == 5:
            v = b[i:i + 4]; i += 4
        elif w == 1:
            v = b[i:i + 8]; i += 8
        else:
            raise ValueError(f"wire type {w}")
        yield f, w, v


def parse_example(rec, want=None):
    """tf.train.Example -> {key: ('bytes', [bytes]) | ('float', np.ndarray) | ('int', np.ndarray)}."""
    out = {}
    for f, _, feats in fields(rec):               # Example.features = 1
        if f != 1:
            continue
        for f2, _, entry in fields(feats):        # Features.feature = 1 (map entry)
            key = val = None
            for f3, _, v in fields(entry):
                if f3 == 1:
                    key = bytes(v).decode()
                elif f3 == 2:
                    val = v
            if want is not None and key not in want:
                continue
            for kind, w, lst in fields(val):      # Feature: 1 bytes_list, 2 float_list, 3 int64_list
                if kind == 1:
                    out[key] = ("bytes", [bytes(v) for _, _, v in fields(lst)])
                elif kind == 2:
                    parts = [bytes(v) for _, _, v in fields(lst)]
                    out[key] = ("float", np.frombuffer(b"".join(parts), "<f4"))
                elif kind == 3:
                    vals = []
                    for _, w2, v in fields(lst):
                        if w2 == 2:               # packed
                            a = np.frombuffer(bytes(v), np.uint8)
                            if a.size and a.max() < 0x80:
                                vals.append(a.astype(np.int64))
                            else:
                                j, xs = 0, []
                                while j < len(v):
                                    x, j = varint(v, j); xs.append(x)
                                vals.append(np.asarray(xs, np.int64))
                        else:
                            vals.append(np.asarray([v], np.int64))
                    out[key] = ("int", np.concatenate(vals) if vals else np.zeros(0, np.int64))
    return out


def records(path, start=0):
    with open(path, "rb") as f:
        f.seek(start)
        while True:
            off = f.tell()
            h = f.read(12)
            if len(h) < 12:
                return
            ln = struct.unpack("<Q", h[:8])[0]
            data = f.read(ln); f.read(4)
            if len(data) < ln:            # truncated prefix download
                return
            yield off, memoryview(data)


def text_of(codes):
    c = np.asarray(codes[:512]); c = c[c > 0]
    return bytes(c.astype(np.uint8).tolist()).decode("utf-8", "replace").strip()


KEYS = {"steps/observation/instruction", "steps/observation/effector_translation", "steps/is_first"}
COLOURS = r"(red|blue|green|yellow)"
SHAPES = r"(star|moon|pentagon|cube|triangle|circle|heart|hexagon|block|square)"
REL = {
    "left_of": rf"left (side )?of (the )?{COLOURS} {SHAPES}",
    "right_of": rf"right (side )?of (the )?{COLOURS} {SHAPES}",
    "above_of": rf"(above|top (side )?of|over) (the )?{COLOURS} {SHAPES}",
    "below_of": rf"(below|bottom (side )?of|under(neath)?|beneath) (the )?{COLOURS} {SHAPES}",
    "next_to": rf"(next to|near|beside|close to|closer to) (the )?{COLOURS} {SHAPES}",
    "to_block": rf"(to|towards|toward|into|touch(es|ing)?) (the )?{COLOURS} {SHAPES}",
}


def main():
    cmd = sys.argv[1]
    if cmd == "index":
        shard = Path(sys.argv[2])
        out = Path(sys.argv[sys.argv.index("--out") + 1]) if "--out" in sys.argv else shard.with_suffix(".index.jsonl")
        n = 0
        with open(out, "w") as fo:
            for k, (off, rec) in enumerate(records(shard)):
                ex = parse_example(rec, KEYS)
                ins = ex["steps/observation/instruction"][1]
                eff = ex["steps/observation/effector_translation"][1].reshape(-1, 2)
                fo.write(json.dumps({"k": k, "offset": off, "bytes": len(rec), "steps": len(eff), "text": text_of(ins),
                                     "eff_first": eff[0].round(4).tolist(), "eff_last": eff[-1].round(4).tolist()}) + "\n")
                n += 1
        print(f"{n} episodes -> {out}")
    elif cmd == "filter":
        rows = [json.loads(l) for l in open(sys.argv[2])]
        cnt, hits = Counter(), []
        for r in rows:
            t = r["text"].lower()
            cat = next((c for c, rx in REL.items() if re.search(rx, t)), None)
            cnt[cat or "other"] += 1
            if cat:
                hits.append((cat, r["k"], r["steps"], r["text"]))
        print(f"{len(rows)} episodes; categories: {dict(cnt)}")
        for h in hits:
            if h[0] in ("left_of", "right_of", "above_of", "below_of", "next_to"):
                print(*h, sep=" | ")
    elif cmd == "extract":
        shard, index, k, out = Path(sys.argv[2]), Path(sys.argv[3]), int(sys.argv[4]), Path(sys.argv[5])
        row = [json.loads(l) for l in open(index)][k]
        off, rec = next(records(shard, row["offset"]))
        ex = parse_example(rec)
        out.mkdir(parents=True, exist_ok=True)
        rgb = ex["steps/observation/rgb"][1]
        for i, jpg in enumerate(rgb):
            (out / f"f{i:03d}.jpg").write_bytes(jpg)
        meta = {"k": k, "text": row["text"], "steps": len(rgb), "keys": sorted(ex),
                "effector_translation": ex["steps/observation/effector_translation"][1].reshape(-1, 2).round(4).tolist(),
                "effector_target_translation": ex["steps/observation/effector_target_translation"][1].reshape(-1, 2).round(4).tolist(),
                "action": ex["steps/action"][1].reshape(-1, 2).round(4).tolist()}
        (out / "meta.json").write_text(json.dumps(meta, indent=1))
        print(f"episode {k}: {len(rgb)} frames, '{row['text']}' -> {out}")
    elif cmd == "grid":   # grid <img> <out.jpg> [--step 20] [--scale 2] [--crop u0,v0,u1,v1]: pixel grid for reading coordinates
        from PIL import Image, ImageDraw
        im = Image.open(sys.argv[2]).convert("RGB")
        step = int(sys.argv[sys.argv.index("--step") + 1]) if "--step" in sys.argv else 20
        sc = int(sys.argv[sys.argv.index("--scale") + 1]) if "--scale" in sys.argv else 2
        u0, v0, u1, v1 = (map(int, sys.argv[sys.argv.index("--crop") + 1].split(",")) if "--crop" in sys.argv
                          else (0, 0, im.width, im.height))
        im = im.crop((u0, v0, u1, v1)).resize(((u1 - u0) * sc, (v1 - v0) * sc), Image.LANCZOS)
        d = ImageDraw.Draw(im)
        for u in range((u0 // step + 1) * step, u1, step):
            x = (u - u0) * sc; major = u % (5 * step) == 0
            d.line([(x, 0), (x, im.height)], fill=(255, 255, 0) if major else (0, 255, 255), width=1)
            if major or step >= 20:
                d.text((x + 2, 2), str(u), fill=(255, 255, 0))
        for v in range((v0 // step + 1) * step, v1, step):
            y = (v - v0) * sc; major = v % (5 * step) == 0
            d.line([(0, y), (im.width, y)], fill=(255, 255, 0) if major else (0, 255, 255), width=1)
            if major or step >= 20:
                d.text((2, y + 2), str(v), fill=(255, 255, 0))
        im.save(sys.argv[3], quality=92)
        print(f"wrote {sys.argv[3]} ({im.width}x{im.height})")


if __name__ == "__main__":
    main()
