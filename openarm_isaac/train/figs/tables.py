"""LaTeX table rows from run metrics (no hand transcription). Usage: python figs/tables.py <table> [split]
Tables: screen (validation screening runs), oracle (state oracle), closed [run] (closed-loop relational), closedseeds
(closed loop with an informative demonstration, one row per training seed), main (seeds and ablations on a split:
val or test), sort [split] (offline sorting), sortclosed [run] (closed-loop sorting), sortswitch [runs] (closed-loop
rule switch for sorting), sorterrors [split] [runs] (where the sorting episodes fail)."""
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


def closed_cells(sm, eps, m):
    halves = [h for r in eps for h in ((r["a"], r["b"]) if "a" in r else (r,))]
    dec = [h["pick_correct"] and h["goal_err_cm"] < 2.0 for h in halves]
    ok = [h["verdict"]["success"] for h, d_ in zip(halves, dec) if d_]
    lo, hi = sm["wilson95"]
    return [str(sm["n"]), f"{sm['rate']:.2f}", f"{lo:.2f}--{hi:.2f}",
            "--" if m in ("wrong_demo", "scripted") else f"{np.mean(dec):.2f}",
            "--" if (m == "wrong_demo" or not ok) else f"{np.mean(ok):.2f}"]


def closedseeds():
    """Closed loop with an informative demonstration, one row per training seed of the pointer-and-match model, and
    the three seeds pooled. Seeds 1 and 2 ran the same 50 tasks; seed 0 ran 100 other tasks from the same generator
    (its run also drew the switch tasks from the episode generator, which changes the sequence)."""
    k = n = 0
    for name, run in [("Seed 0", "gate_m1_ptr_s0"), ("Seed 1", "main_m1_s1"), ("Seed 2", "main_m1_s2")]:
        d = load(R / run / "eval_main_seed100.json")
        if d is None or "informative" not in d["summary"]:
            print(f"% {name}: not run yet"); continue
        sm = d["summary"]["informative"]; k += sm["success"]; n += sm["n"]
        print(" & ".join([name] + closed_cells(sm, d["episodes"]["informative"], "informative")) + r" \\")
    if n:
        z = 1.96; ph = k / n; den = 1 + z * z / n; c = (ph + z * z / (2 * n)) / den; hw = z * np.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / den
        print(f"% pooled over seeds: {k}/{n} = {ph:.3f}, Wilson {c - hw:.2f}--{c + hw:.2f}")


def closed(run="gate_m1_ptr_s0"):
    """Closed-loop table from eval_policy outputs: success with Wilson interval, decision accuracy (right cylinder and
    goal within 2 cm, per execution) and success given a right decision (the executor's share). The relation switch
    row comes from the rerun with the fixed second-goal sampler (eval_switch_seed400.json) when it exists."""
    files = [R / run / f for f in ("eval_main_seed100.json", "eval_controls_seed200.json", "eval_scripted_seed300.json", "eval_switch_seed400.json")]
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
        print(" & ".join([names[m]] + closed_cells(sm, eps, m)) + r" \\")


# P: pointer and match; G: goal given the pick; D: destination pointer; R: rule relabelling; S: joint stop decision;
# N: neighbourhood appearance embedding
SORT_RUNS = [("Plain model", "sort_m0_s0"), ("\\quad + G", "sort_gp_s0"), ("\\quad + P", "sort_ptr_s0"), ("\\quad + P + G", "sort_m1_s0"),
             ("\\quad + P + G + D", "sort_dst_s0"), ("\\quad + P + G + R", "sort_aug_s0"), ("\\quad + P + G + D + R", "sort_m2_s0"),
             ("\\quad + P + G + D + R + S", "sort_m3_s0"), ("\\quad + P + G + D + R + S + N", "sort_m4_s0"),
             ("Plain model + R", "sort_m0aug_s0")]
DATA = Path(__file__).resolve().parents[2] / "data"


def sort_first(run, split):
    """First decisions split into object and bin, from the per-pair predictions of icl.eval_sort_ckpt: with the pair's
    own demonstration and with the swapped one, the share of pairs (where the rule sorts something) whose pick is an
    object that rule sorts, and the share of those put in that object's bin; plus how often the model stops when the
    swapped rule sorts nothing in the scene."""
    d = load(R / run / f"eval_{split}_rows.json")
    pairs = [json.loads(l) for l in open(DATA / f"sort_{split}" / "index.jsonl")]
    assign = [{(o["colour"], o["kind"]): o["outcome"] for o in p["demo"]["objects"].values()} for p in pairs]
    res = {}
    for cond in ("own", "swap"):
        n = obj = bin_ = n_empty = stop_empty = 0
        for i, p in enumerate(pairs):
            if cond == "swap" and str(i) not in d["swaps"]:
                continue
            objs = p["execution"]["objects"]
            rule = ({k: o["outcome"] for k, o in objs.items()} if cond == "own"
                    else {k: assign[d["swaps"][str(i)]][(o["colour"], o["kind"])] for k, o in objs.items()})
            pr = d["pred"][str(i)][cond]
            if all(b == "leave" for b in rule.values()):
                n_empty += 1; stop_empty += pr is None; continue
            n += 1
            if pr is not None and rule[pr[0]] != "leave":
                obj += 1; bin_ += pr[1] == rule[pr[0]]
        res[cond] = {"n": n, "object": obj / n, "bin": bin_ / max(obj, 1), "n_empty": n_empty, "stop_empty": stop_empty}
    return res


def sort(split="test"):
    """Offline sorting (icl.eval_sort_ckpt), one row per model. With the pair's own demonstration: share of steps whose
    pick is an object still to be sorted, episodes with every step right (set-valued: any object still to be sorted,
    placed within 2 cm of its slot, and a right stop), the same on held-out rules and with no demonstration. First
    decisions: object the rule sorts, and its bin given that (own demonstration); right with no demonstration; and on
    exclusive swaps (no decision is right under both rules) right under the swapped rule / under the own rule."""
    for name, run in SORT_RUNS:
        r = load(R / run / f"eval_{split}.json")
        if r is None:
            print(f"% {name}: missing {run}/eval_{split}.json"); continue
        a, h, n, ff = r["informative"]["all"], r["informative"]["held_out"], r["no_demo"]["all"], r["first_frame"]
        sx = ff["swap_exclusive"]; fs = sort_first(run, split)
        print(" & ".join([name, f(a["pick_valid"]), f(a["episode_ok_set"]), f(h["episode_ok_set"]), f(n["episode_ok_set"]),
                          f(fs["own"]["object"]), f(fs["own"]["bin"]), f(ff["no_demo"]), f(sx["follow"]), f(sx["keep"])]) + r" \\")
        cfg = load(R / run / "config.json") or {}
        print(f"% {run}: best step {r['step']} of {cfg.get('steps')}, n pairs {a['n_pairs']}, held-out pairs {h.get('n_pairs')}, step right {f(a['step_ok_set'])}, "
              f"stop acc {f(a['stop_acc'])}, first decision right {f(ff['informative'])} (held out {f(ff['informative_held_out'])}), no-demo valid next {f(n['pick_valid'])}, "
              f"swaps {ff['swap']['n']} (follow {f(ff['swap']['follow'])}, keep {f(ff['swap']['keep'])}), exclusive {sx['n']}; "
              f"swapped rule sorts something in {fs['swap']['n']}: object {f(fs['swap']['object'])}, bin given object {f(fs['swap']['bin'])}; "
              f"sorts nothing in {fs['swap']['n_empty']}: stops in {fs['swap']['stop_empty']}")


def sorterrors(split="test", *runs):
    """Where the sorting episodes fail, from the per-step rows of icl.eval_sort_ckpt (pair's own demonstration): the
    first wrong step of every episode by kind, the goal error of valid picks, and what the wrong first picks are."""
    pairs = [json.loads(l) for l in open(DATA / f"sort_{split}" / "index.jsonl")]
    for run in runs or ("sort_m1_s0", "sort_m2_s0"):
        d = load(R / run / f"eval_{split}_rows.json")
        if d is None:
            print(f"% {run}: missing"); continue
        by = {}
        for r in d["rows"]:
            by.setdefault(r["pair"], []).append(r)
        first, by_k = {}, {}
        for rs in by.values():
            err = "right"
            for r in sorted(rs, key=lambda r: r["j"]):
                if r["stop"]:
                    if not r["stop_pred"]: err = "no stop at the end"
                elif r["stop_pred"]: err = "early stop"
                elif not r["pick_valid"]: err = "wrong object"
                elif r["goal_err_set_m"] >= 0.02: err = "goal off by 2 cm or more"
                if err != "right": break
            first[err] = first.get(err, 0) + 1
            k = len(rs) - 1; by_k.setdefault(k, []).append(err == "right")
        ge = np.array([r["goal_err_set_m"] for r in d["rows"] if not r["stop"] and not r["stop_pred"] and r["pick_valid"]]) * 100
        wrong = {}
        for i, p in enumerate(pairs):
            pr = d["pred"][str(i)]["own"]; objs = p["execution"]["objects"]
            if pr is None or objs[pr[0]]["outcome"] != "leave":
                continue
            o = objs[pr[0]]; st = {(q["colour"], q["kind"]) for q in objs.values() if q["outcome"] != "leave"}
            col = any(c == o["colour"] for c, _ in st); size = any(k == o["kind"] for _, k in st)
            key = ("colour of a sorted type" if col else "other colour") + ", " + ("size of a sorted type" if size else "other size")
            wrong[key] = wrong.get(key, 0) + 1
        print(f"% {run} ({split}): episodes {len(by)}, first error {dict(sorted(first.items(), key=lambda kv: -kv[1]))}; "
              f"right by objects to sort {', '.join(f'{k}: {sum(v)}/{len(v)}' for k, v in sorted(by_k.items()))}; "
              f"goal error of valid picks: median {np.median(ge):.2f} cm, 2 cm or more in {int((ge >= 2).sum())}/{len(ge)}; "
              f"wrong first picks {sum(wrong.values())}: {wrong}")


def sortclosed(run="sort_m0_s0"):
    """Closed-loop sorting (scripts/eval_sort.py): success with Wilson interval and the share of episodes that moved
    exactly the right set of objects; comment lines give the failure reasons, success by number of objects to sort
    and, for the demonstration of another rule, how often exactly that rule's objects were moved."""
    found, eps = {}, {}
    for fn in ("eval_sort_main_seed100.json", "eval_sort_controls_seed200.json"):
        d = load(R / run / fn)
        if d:
            found.update(d["summary"]); eps.update(d["episodes"])
    names = {"informative": "Informative demonstration", "final_only": "Final image only", "no_demo": "No demonstration",
             "wrong_demo": "Demonstration of another rule", "scripted": "Scripted ceiling (true decisions)"}
    for m in names:
        if m not in found:
            print(f"% {m}: not run yet"); continue
        sm = found[m]; lo, hi = sm["wilson95"]
        print(" & ".join([names[m], str(sm["n"]), f"{sm['rate']:.2f}", f"{lo:.2f}--{hi:.2f}", f(sm["correct_object_set"])]) + r" \\")
        by_n = {}
        for r in eps[m]:
            by_n.setdefault(r["n_sortable"], []).append(r["verdict"]["success"])
        print(f"% {m}: {sm['success']}/{sm['n']}, reasons {sm['reasons']}, success by objects to sort "
              + ", ".join(f"{k}: {sum(v)}/{len(v)}" for k, v in sorted(by_n.items()))
              + (f", followed the other rule {f(sm.get('followed_wrong_demo'))}" if m == "wrong_demo" else ""))


def wilson(k, n, z=1.96):
    ph = k / n; den = 1 + z * z / n; c = (ph + z * z / (2 * n)) / den
    hw = z * np.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / den
    return c - hw, c + hw


def sortswitch(*runs, fn="eval_sort_switch_seed400.json"):
    """Closed-loop rule switch for sorting (scripts/eval_sort.py --modes switch), one row per model: pairs, pairs
    where both executions succeed (Wilson interval), success of the execution shown the pair's own demonstration and
    of the one shown the other rule's demonstration, and the share of executions under the other rule that moved
    exactly the objects that rule sorts. Comment line: failure reasons of each half."""
    names = dict((r, n.replace("\\quad ", "")) for n, r in SORT_RUNS)
    for run in runs or ("sort_m1_s0", "sort_m2_s0"):
        d = load(R / run / fn)
        if d is None or "switch" not in d["summary"]:
            print(f"% {run}: no rule switch run"); continue
        sm, eps = d["summary"]["switch"], d["episodes"]["switch"]
        n = len(eps); k = sum(r["verdict"]["success"] for r in eps); lo, hi = wilson(k, n)
        ka = sum(r["a"]["verdict"]["success"] for r in eps); kb = sum(r["b"]["verdict"]["success"] for r in eps)
        print(" & ".join([names.get(run, run), str(n), f"{k / n:.2f}", f"{lo:.2f}--{hi:.2f}", f"{ka / n:.2f}", f"{kb / n:.2f}",
                          f(float(np.mean([r["b"]["correct_set"] for r in eps])))]) + r" \\")
        print(f"% {run}: both {k}/{n}, own demonstration {ka}/{n} {sm.get('half_a_reasons')}, other rule {kb}/{n} {sm.get('half_b_reasons')}, "
              f"pairs with no decision shared by the two rules {sum(r['shared_decisions'] == 0 for r in eps)}")


if __name__ == "__main__":
    {"screen": screen, "oracle": oracle, "closed": lambda: closed(*sys.argv[2:3]), "closedseeds": closedseeds, "main": lambda: main(sys.argv[2] if len(sys.argv) > 2 else "test"),
     "sort": lambda: sort(sys.argv[2] if len(sys.argv) > 2 else "test"), "sortclosed": lambda: sortclosed(*sys.argv[2:3]),
     "sortswitch": lambda: sortswitch(*sys.argv[2:]), "sorterrors": lambda: sorterrors(*sys.argv[2:])}[sys.argv[1]]()
