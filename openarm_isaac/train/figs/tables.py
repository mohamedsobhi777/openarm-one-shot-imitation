"""LaTeX table rows from run metrics (no hand transcription). Usage: python figs/tables.py <table> [split]
Tables: screen (validation screening runs), oracle (state oracle), closed (closed-loop relational), main (seeds and
ablations on a split: val or test), sort [split] (offline sorting), sortclosed (closed-loop sorting)."""
import json, sys
from pathlib import Path
import numpy as np

R = Path(__file__).resolve().parents[2] / "runs"
RO = Path(__file__).resolve().parents[2] / "runs_old"


def load(path):
    try:
        t = Path(path).read_text().strip()
        return json.loads(t) if t else None
    except FileNotFoundError:
        return None


def f(x, nd=2):
    return "--" if x is None else f"{x:.{nd}f}"


def row(r):
    a, h, s = r["all"], r["held_out"], r.get("swap") or {}
    return [f(a["pick_obj_acc"]), f(a["pick_obj_acc_multi"]), f(a["goal_within_2cm"]), f(a["both_obj_ok"]), f(h["both_obj_ok"]), f(s.get("pick_follow"))]


def screen():
    items = [("Unchanged (earlier run)", "7k", RO / "main_s0_pool2" / "eval_val.json"),
             ("Unchanged", "20k", R / "gate_m0_linear_s0.val.json"),
             ("Pointer + match", "8k", R / "gate_m1_ptr_s0.val.json"),
             ("Pointer + match + cell colours", "8k", R / "gate_m2_ptr_rgb_s0.val.json"),
             ("Cell colours only", "8k", R / "gate_m2b_rgb_s0.val.json")]
    for name, steps, p in items:
        r = load(p)
        if r is None:
            print(f"% {name}: missing {p}"); continue
        best = f" (best {r['step'] // 1000}k)" if str(r["step"] // 1000) + "k" != steps else ""
        print(" & ".join([name, steps + best] + row(r)) + r" \\")


def main(split="test"):
    groups = [("Pointer + match, 8k", ["gate_m1_ptr_s0", "main_m1_s1", "main_m1_s2"]),
              ("Unchanged, 20k", ["gate_m0_linear_s0", "main_m0_s1", "main_m0_s2"]),
              ("Fixed pairs", ["abl_m1_fixed_s0"]), ("Re-pairing, no label augmentation", ["abl_m1_noaug_s0"]),
              ("External camera only", ["abl_m1_extonly_s0"]),
              ("250 training pairs", ["abl_m1_n250_s0"]), ("500 training pairs", ["abl_m1_n500_s0"]), ("1000 training pairs", ["abl_m1_n1000_s0"])]
    keys = [("all", "pick_obj_acc"), ("all", "pick_obj_acc_multi"), ("all", "goal_within_2cm"), ("all", "both_obj_ok"), ("held_out", "both_obj_ok"), ("swap", "pick_follow")]
    for name, runs in groups:
        rs = [load(R / f"{n}.{split}.json") for n in runs]
        rs = [r for r in rs if r]
        if not rs:
            print(f"% {name}: no results"); continue
        cells = []
        for g, k in keys:
            v = [r[g][k] for r in rs if r.get(g) and r[g].get(k) is not None]
            cells.append("--" if not v else (f"{np.mean(v):.2f}" if len(v) == 1 else f"{np.mean(v):.2f} $\\pm$ {np.std(v, ddof=1):.2f}"))
        print(" & ".join([name + (f" ({len(rs)} seeds)" if len(rs) > 1 else "")] + cells) + r" \\")


def oracle():
    """Last evaluation of each state-oracle run (the 60k-schedule run: its 10k and 20k evaluations)."""
    items = [("Transformer", "gate_m4_state_s0", None), ("\\quad + auxiliary pointer to the moved object", "gate_m4_state_auxmoved_s0", None),
             ("\\quad + moved object flagged in the input (privileged)", "gate_m4_state_movedflag_s0", None),
             ("\\quad goal loss weight 0.05", "gate_m4_state_gw005_s0", None), ("\\quad pick loss only", "gate_m4_state_pickonly_s0", None),
             ("\\quad 60k-step schedule (stopped near 23k)", "gate_m4_state_long60k_s0", 10000), ("", "gate_m4_state_long60k_s0", 20000),
             ("Pointer + match pathway", "gate_m4_state_match_s0", None)]
    for name, run, step in items:
        L = json.loads((R / run / "log.json").read_text())
        r = L[-1] if step is None else next(x for x in L if x["step"] == step)
        a, sw = r["all"], r["swap"]
        goal_trained = "pickonly" not in run
        cells = [f"{r['step'] // 1000}k", f(a["pick_obj_acc_multi"]), f(sw["pick_follow"]),
                 f(a["goal_within_2cm"]) if goal_trained else "--", f(a["both_obj_ok"]) if goal_trained else "--"]
        print(" & ".join([name] + cells) + r" \\")


def closed(run="gate_m1_ptr_s0"):
    """Closed-loop table from eval_policy outputs: success with Wilson interval, decision accuracy (right cylinder and
    goal within 2 cm, per execution) and success given a right decision (the executor's share)."""
    files = [R / run / f for f in ("eval_main_seed100.json", "eval_controls_seed200.json", "eval_scripted_seed300.json")]
    names = {"informative": "Informative demonstration", "switch_obj": "Object switch (pairs)", "switch": "Relation switch (pairs)",
             "final_only": "Final image only", "no_demo": "No demonstration", "wrong_demo": "Demonstration of another task",
             "scripted": "Scripted ceiling (true decision)"}
    order = ["informative", "switch_obj", "switch", "final_only", "no_demo", "wrong_demo", "scripted"]
    found = {}
    for fp in files:
        d = load(fp)
        if d:
            for m in d["summary"]:
                found[m] = (d["summary"][m], d["episodes"][m])
    for m in order:
        if m not in found:
            print(f"% {m}: not run yet"); continue
        sm, eps = found[m]
        halves = [h for r in eps for h in ((r["a"], r["b"]) if "a" in r else (r,))]
        dec = [h["pick_correct"] and h["goal_err_cm"] < 2.0 for h in halves]
        ok = [h["verdict"]["success"] for h, d_ in zip(halves, dec) if d_]
        lo, hi = sm["wilson95"]
        cells = [str(sm["n"]), f"{sm['rate']:.2f}", f"{lo:.2f}--{hi:.2f}",
                 "--" if m in ("wrong_demo", "scripted") else f"{np.mean(dec):.2f}",
                 "--" if (m == "wrong_demo" or not ok) else f"{np.mean(ok):.2f}"]
        print(" & ".join([names[m]] + cells) + r" \\")


SORT_RUNS = [("Plain model, 20k", "sort_m0_s0"), ("\\quad + goal given the pick, 15k", "sort_gp_s0"),
             ("\\quad + pointer and match, 15k", "sort_ptr_s0"), ("\\quad + both, 15k", "sort_m1_s0")]


def sort(split="test"):
    """Offline sorting (icl.eval_sort_ckpt), one row per model: valid next object, step and episode right (set-valued:
    any object still to be sorted, placed within 2 cm of its slot) with the pair's own demonstration, episode right
    on held-out rules and with no demonstration, then first-frame decisions (bin level) with the own, no and a
    swapped demonstration (exclusive swaps: no decision is right under both rules)."""
    for name, run in SORT_RUNS:
        r = load(R / run / f"eval_{split}.json")
        if r is None:
            print(f"% {name}: missing {run}/eval_{split}.json"); continue
        a, h, n, ff = r["informative"]["all"], r["informative"]["held_out"], r["no_demo"]["all"], r["first_frame"]
        sx = ff["swap_exclusive"]
        print(" & ".join([name, f(a["pick_valid"]), f(a["step_ok_set"]), f(a["episode_ok_set"]), f(h["episode_ok_set"]), f(n["episode_ok_set"]),
                          f(ff["informative"]), f(ff["no_demo"]), f(sx["follow"]), f(sx["keep"])]) + r" \\")
        print(f"% {run}: step {r['step']}, n pairs {a['n_pairs']}, held-out pairs {h.get('n_pairs')}, stop acc {f(a['stop_acc'])}, "
              f"no-demo valid next {f(n['pick_valid'])}, swaps {ff['swap']['n']} (follow {f(ff['swap']['follow'])}, keep {f(ff['swap']['keep'])}), exclusive {sx['n']}")


def sortclosed(run="sort_m0_s0"):
    """Closed-loop sorting (scripts/eval_sort.py): success with Wilson interval and the share of episodes that moved
    exactly the right set of objects."""
    found = {}
    for fn in ("eval_sort_main_seed100.json", "eval_sort_controls_seed200.json"):
        d = load(R / run / fn)
        if d:
            found.update(d["summary"])
    names = {"informative": "Informative demonstration", "final_only": "Final image only", "no_demo": "No demonstration",
             "wrong_demo": "Demonstration of another rule", "scripted": "Scripted ceiling (true decisions)"}
    for m in names:
        if m not in found:
            print(f"% {m}: not run yet"); continue
        sm = found[m]; lo, hi = sm["wilson95"]
        print(" & ".join([names[m], str(sm["n"]), f"{sm['rate']:.2f}", f"{lo:.2f}--{hi:.2f}", f(sm["correct_object_set"]),
                          f(sm.get("followed_wrong_demo")) if m == "wrong_demo" else "--"]) + r" \\")


if __name__ == "__main__":
    {"screen": screen, "oracle": oracle, "closed": closed, "main": lambda: main(sys.argv[2] if len(sys.argv) > 2 else "test"),
     "sort": lambda: sort(sys.argv[2] if len(sys.argv) > 2 else "test"), "sortclosed": lambda: sortclosed(*sys.argv[2:3])}[sys.argv[1]]()
