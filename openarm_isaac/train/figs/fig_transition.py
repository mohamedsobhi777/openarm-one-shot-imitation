"""Figure: training pick loss of the image model and of the state oracle, showing the late transition of the
unchanged models and the fast learning with the pointer-and-match pathway. Reads the run logs in ../runs.
Usage: python figs/fig_transition.py <out.pdf|png>"""
import re, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = Path(__file__).resolve().parents[2] / "runs"


def image_loss(name):
    st, lo = [], []
    for line in open(R / f"{name}.log", errors="ignore"):
        m = re.match(r"step (\d+) loss [\d.]+ \{'pick': ([\d.]+)", line)
        if m:
            st.append(int(m.group(1))); lo.append(float(m.group(2)))
    return np.array(st), np.array(lo)


def oracle_loss(name):
    st, lo = [], []
    for line in open(R / f"{name}.log", errors="ignore"):
        m = re.match(r"step (\d+) pick ([\d.]+) goal_cm", line)
        if m:
            st.append(int(m.group(1))); lo.append(float(m.group(2)))
    return np.array(st), np.array(lo)


def smooth(y, k):
    if len(y) < k:
        return y
    c = np.convolve(y, np.ones(k) / k, mode="valid")
    return np.concatenate([y[:k - 1], c])


plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.4))
for runs, lab, cols in [(["gate_m0_linear_s0", "main_m0_s1", "main_m0_s2"], "unchanged model, seeds 0/1/2 (20k)", ["#c0392b", "#e74c3c", "#f1948a"]),
                        (["gate_m1_ptr_s0", "main_m1_s1", "main_m1_s2"], "pointer + match, seeds 0/1/2 (8k)", ["#1f4e79", "#2471a3", "#7fb3d5"])]:
    for k, (name, col) in enumerate(zip(runs, cols)):
        s, l = image_loss(name); ax[0].plot(s / 1000, smooth(l, 5), color=col, lw=1.0, label=lab if k == 0 else None)
ax[0].set_title("Image model: training pick loss", fontsize=8)
for name, lab, col in [("gate_m4_state_long60k_s0", "Transformer (60k schedule, stopped near 23k)", "#c0392b"), ("gate_m4_state_s0", "Transformer (8k schedule)", "#e59866"),
                       ("gate_m4_state_match_s0", "pointer + match (8k schedule)", "#2471a3")]:
    s, l = oracle_loss(name); ax[1].plot(s / 1000, smooth(l, 3), color=col, lw=1.2, label=lab)
ax[1].set_title("State oracle: training pick loss", fontsize=8)
for a in ax:
    a.axhline(np.log(2), color="0.5", lw=0.8, ls="--"); a.text(0.2, np.log(2) + 0.04, r"$\ln 2$", color="0.4", fontsize=7)
    a.set_xlabel("training step (thousands)"); a.set_ylim(0, 2.0); a.legend(frameon=False, fontsize=6.5, loc="upper right")
ax[0].set_ylabel("cross-entropy")
fig.tight_layout()
fig.savefig(sys.argv[1], dpi=200, bbox_inches="tight")
print("saved", sys.argv[1])
