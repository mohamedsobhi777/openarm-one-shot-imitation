"""Figure: the first error of every test episode, per sorting model (one stacked bar of 150 episodes per model): the
models of tables.py SORT_RUNS and, after the model with all six changes, its later variants with K and with K and T.

Segments in the order of the decision: right episodes, then first error = wrong object, wrong place (goal 2 cm or
more from the object's slot: wrong bin or wrong slot), early stop, no stop at the end. Input: the per-step rows of
icl.eval_sort_ckpt (<run>/eval_<split>_rows.json), scored as in tables.py sorterrors. Runs without rows are skipped.

python figs/fig_sort_errors.py <out.png> [split]     (system python: matplotlib)

Colours: slots 1-5 of the categorical palette of the dataviz reference, in fixed order (validated on a white
surface: adjacent pairs separate under colour-vision deficiency; three slots are below 3:1 contrast, so every
segment that has room carries its count and the counts are also given in the report's text and table).
"""
import json, sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import PathPatch, Patch
from matplotlib.path import Path as MPath
sys.path.insert(0, str(Path(__file__).resolve().parent))
from tables import R, SORT_RUNS, first_error, load

KINDS = [("right", "right", "#2a78d6", "#ffffff"),
         ("wrong object", "wrong object", "#eb6834", "#ffffff"),
         ("goal off by 2 cm or more", "wrong place", "#1baf7a", "#ffffff"),
         ("early stop", "stops early", "#eda100", "#0b0b0b"),
         ("no stop at the end", "does not stop", "#e87ba4", "#ffffff")]
INK, INK2, GRID, AXIS = "#0b0b0b", "#52514e", "#e1e0d9", "#c3c2b7"
LATER = [("all six + K", "sort_m7_s0"), ("all six + K + T", "sort_m8_s0")]   # pointer to the left objects; loss on the match


def segment(ax, x0, x1, y, h, color, round_end, rx, ry):
    """One bar segment from x0 to x1 centred on y; the data end (right) is rounded when round_end."""
    lo, hi = y - h / 2, y + h / 2
    if not round_end or x1 - x0 <= rx:
        verts = [(x0, lo), (x1, lo), (x1, hi), (x0, hi), (x0, lo)]; codes = [MPath.MOVETO] + [MPath.LINETO] * 3 + [MPath.CLOSEPOLY]
    else:
        verts = [(x0, lo), (x1 - rx, lo), (x1, lo), (x1, lo + ry), (x1, hi - ry), (x1, hi), (x1 - rx, hi), (x0, hi), (x0, lo)]
        codes = [MPath.MOVETO, MPath.LINETO, MPath.CURVE3, MPath.CURVE3, MPath.LINETO, MPath.CURVE3, MPath.CURVE3, MPath.LINETO, MPath.CLOSEPOLY]
    ax.add_patch(PathPatch(MPath(verts, codes), facecolor=color, edgecolor="none", zorder=3))


def main():
    out = sys.argv[1]; split = sys.argv[2] if len(sys.argv) > 2 else "test"
    bars = []
    runs = []
    for name, run in SORT_RUNS:   # the rows of the report's table, and after the model with all six changes its two later variants
        runs.append((name, run))
        if run == "sort_m4_s0":
            runs += LATER
    for name, run in runs:
        d = load(R / run / f"eval_{split}_rows.json")
        if d is None:
            continue
        by = {}
        for r in d["rows"]:
            by.setdefault(r["pair"], []).append(r)
        errs = [first_error(rs) for rs in by.values()]
        bars.append((name.replace("\\quad ", "").replace(" model", ""), [errs.count(k) for k, *_ in KINDS], len(by)))
    n = len(bars); total = max(b[2] for b in bars)
    fig_w, bar_in, band_in = 6.6, 0.15, 0.25
    fig, ax = plt.subplots(figsize=(fig_w, n * band_in + 0.92), dpi=300)
    fig.subplots_adjust(left=0.245, right=0.985, top=1 - 0.40 / (n * band_in + 0.92), bottom=0.40 / (n * band_in + 0.92))
    ax.set_xlim(0, total); ax.set_ylim(n - 0.5, -0.5)
    fig.canvas.draw()
    px_per_x = ax.transData.transform((1, 0))[0] - ax.transData.transform((0, 0))[0]
    px_per_y = abs(ax.transData.transform((0, 1))[1] - ax.transData.transform((0, 0))[1])
    h = bar_in * fig.dpi / px_per_y                                # bar thickness in y units
    gap = 0.012 * fig.dpi / px_per_x                               # surface gap between segments (0.012 in), in episodes
    r_px = 0.028 * fig.dpi; rx, ry = r_px / px_per_x, r_px / px_per_y
    rend = fig.canvas.get_renderer()
    for y, (name, counts, _) in enumerate(bars):
        x = 0.0; last = max(i for i, c in enumerate(counts) if c > 0)
        for i, (c, (_, _, color, ink)) in enumerate(zip(counts, KINDS)):
            if c == 0:
                continue
            x0, x1 = x + (gap / 2 if x > 0 else 0), x + c - (gap / 2 if i != last else 0)
            segment(ax, x0, x1, y, h, color, i == last, rx, ry)
            t = ax.text(x0 + 0.035 * fig.dpi / px_per_x, y, str(c), color=ink, fontsize=6.5, va="center_baseline", ha="left", zorder=4)
            if t.get_window_extent(rend).width + 0.07 * fig.dpi > (x1 - x0) * px_per_x:
                t.remove()                                         # no room: the count stays in the text and table
            x += c
    ax.set_yticks(range(n)); ax.set_yticklabels([b[0] for b in bars], fontsize=7.5, color=INK)
    ax.set_xticks(range(0, total + 1, 25)); ax.tick_params(axis="x", labelsize=7, colors=INK2, length=0, pad=3)
    ax.tick_params(axis="y", length=0, pad=5)
    ax.set_xlabel(f"Episodes of the {split} split, by their first error", fontsize=7.5, color=INK2, labelpad=3)
    ax.grid(axis="x", color=GRID, linewidth=0.5, zorder=0); ax.set_axisbelow(True)
    for side in ("top", "right", "bottom"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_color(AXIS); ax.spines["left"].set_linewidth(0.6)
    leg = ax.legend(handles=[Patch(facecolor=c, edgecolor="none", label=lab) for _, lab, c, _ in KINDS], loc="lower left",
                    bbox_to_anchor=(0.0, 1.0), ncol=len(KINDS), frameon=False, fontsize=7.5, handlelength=1.0, handleheight=0.8,
                    columnspacing=1.4, handletextpad=0.5, borderaxespad=0.3)
    for t in leg.get_texts():
        t.set_color(INK)
    fig.savefig(out)
    print("wrote", out)
    for name, counts, tot in bars:
        print(f"  {name:22s}", dict(zip([k[1] for k in KINDS], counts)), "of", tot)


if __name__ == "__main__":
    main()
