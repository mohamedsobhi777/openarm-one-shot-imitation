"""Figure: what the sorting pathway points at, for one test pair. Top row: the demonstration frames with the pick
pointer of each step (circle, in the frame before the step) and its destination pointer (square, in the frame after
it). Bottom row: the execution frames with the model's decision (circle on the pick, square on the goal, labelled
with the demonstration step that the picked patch matches best) or its stop.

Input: a dump from icl.dump_sort_pointers. The execution frames are the recorded ones (the scene after the pair's
own steps), so the pair should be one where the model's picks follow the recorded order (the script checks this).
python figs/fig_sort_pointers.py <dump.json> <pair> <out.png>   (system python: matplotlib, PIL)
"""
import json, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.patches import Circle, Rectangle, FancyArrowPatch
from PIL import Image

CROP = (16, 112, 436, 292)     # u0, v0, u1, v1 of the external image: the part of the table that holds objects and trays
STROKE = [pe.withStroke(linewidth=2.6, foreground="black")]


def mark(ax, kind, uv, label, away=(-1.0, 1.0)):
    """Circle (pick) or square (goal) at pixel uv; the label sits on the side given by `away` (unit-ish vector)."""
    u, v = uv[0] - CROP[0], uv[1] - CROP[1]
    for lw, col in ((3.4, "black"), (1.6, "white")):
        if kind == "pick":
            ax.add_patch(Circle((u, v), 17, fill=False, ec=col, lw=lw))
        else:
            ax.add_patch(Rectangle((u - 15, v - 15), 30, 30, fill=False, ec=col, lw=lw))
    if label:
        right = away[0] <= 0                     # label on the right unless the other mark is there
        ax.text(u + (21 if right else -21), v + (-15 if away[1] >= 0 else 15), label, color="white", fontsize=8, fontweight="bold",
                path_effects=STROKE, ha="left" if right else "right", va="center")


def main():
    dump, pair, out = json.load(open(sys.argv[1])), sys.argv[2], sys.argv[3]
    root = Path(__file__).resolve().parents[2] / "data" / Path(dump["data"]).name          # openarm_isaac/data/<split>
    rec = [json.loads(l) for l in open(root / "index.jsonl")][int(pair)]
    p = dump["pairs"][pair]; K = len(p["demo_order"]); frames = p["frames"]
    ncol = max(K + 1, len(frames))
    fig, axes = plt.subplots(2, ncol, figsize=(7.0, 7.0 / ncol * (CROP[3] - CROP[1]) / (CROP[2] - CROP[0]) * 2 + 0.62), dpi=220)

    def show(ax, half, k, title):
        img = Image.open(root / rec[half]["frames"][k]["overhead"]).convert("RGB").crop(CROP)
        ax.imshow(img); ax.set_xticks([]); ax.set_yticks([]); ax.set_title(title, fontsize=8, pad=3)
        for s in ax.spines.values():
            s.set_linewidth(0.5)

    for ax in axes.ravel():
        ax.axis("off")
    f0 = frames[0]
    for k in range(K + 1):
        ax = axes[0, k]; ax.axis("on")
        show(ax, "demo", k, "Demonstration, start" if k == 0 else f"Demonstration, after step {k}")
        if k < K:
            mark(ax, "pick", f0["pick_pointer_px"][k], f"{k + 1}")
        if k > 0:
            mark(ax, "goal", f0["dest_pointer_px"][k - 1], f"{k}")
    objs = rec["execution"]["objects"]
    for j, fr in enumerate(frames):
        ax = axes[1, j]; ax.axis("on")
        show(ax, "execution", j, f"New scene, decision {j + 1}" + (": stop" if fr["stop"] else ""))
        if fr["stop"]:
            continue
        step = int(np.argmax(fr["step_weights"])) + 1
        a = np.array(fr["pick_px"]) - CROP[:2]; b = np.array(fr["goal_px"]) - CROP[:2]; d = (b - a) / np.linalg.norm(b - a)
        mark(ax, "pick", fr["pick_px"], f"as {step}", away=d); mark(ax, "goal", fr["goal_px"], "")
        if j < len(p["exec_labels_px"]) and np.linalg.norm(np.array(fr["pick_px"]) - p["exec_labels_px"][j]) > 1.5 * dump["patch_px"]:
            print(f"WARNING: decision {j + 1} picks another object than the recorded step {j + 1}: the next frame does not show its result")
        ax.add_patch(FancyArrowPatch(a + 19 * d, b - 17 * d, arrowstyle="-|>", mutation_scale=7, lw=1.2, color="white", path_effects=STROKE))
    fig.subplots_adjust(left=0.004, right=0.996, top=0.93, bottom=0.01, wspace=0.03, hspace=0.22)
    fig.savefig(out); print("wrote", out, "| pair", pair, p["instruction"])
    print("execution order recorded:", p["exec_order"], [(objs[n]["colour"], objs[n]["kind"], objs[n]["outcome"]) for n in p["exec_order"]])


if __name__ == "__main__":
    main()
