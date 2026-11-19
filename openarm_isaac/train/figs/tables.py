"""LaTeX table rows from run metrics (no hand transcription). Usage: python figs/tables.py <table> [split]
Tables: screen (validation screening runs), oracle (state oracle), closed [run] (closed-loop relational), closedseeds
(closed loop with an informative demonstration, one row per training seed), main (seeds and ablations on a split:
val or test), sort [split] (offline sorting), sortclosed [run] (closed-loop sorting), sortswitch [runs] (closed-loop
rule switch for sorting), sorterrors [split] [runs] (where the sorting episodes fail), sortseeds <split> <runs> (offline
sorting, mean over training seeds), sortpaired [run_a run_b] (paired closed-loop comparison of two sorting models), sortstops <split> <runs> (where the
stop decision errs), sort2 [split_a split_b seed groups] (the sorting models on two test splits),
sortheld <split,split> <runs> (seen against held-out rules, per split and pooled),
sortsteps <split,split> <runs> (is the rule applied to every object, or each demonstrated step done once),
physdemo [run] (rendered against physically executed demonstration, relational task), sortsize [runs] (training-set size),
sortsplits [seed groups] (episodes right on every evaluation split),
sortprior <split,split> <runs> (stop errors beside the share of stop labels per (demo steps, objects sorted) in training),
sortphysdemo [run] (sorting: rendered against executed demonstration), sortevidence <split,split> <runs> (stop head against pick evidence),
sortclosedcount [runs] (closed-loop sorting failures by demonstration steps against objects to sort),
sortstopwhy <split,split> <runs> (missing stops by half-matching objects, early stops by second object of a type),
sortnew <run[,run]> ... (later sorting variants on the four splits), sortcompare <run a> <run b> [split,split] (two runs on the same episodes),
sorttypematch <split,split> <runs> (does the match rank a demonstration object of the object's own type first),
sortabstain <runs> (offline effect of the switch that stops on a demonstration without a step),
sortrender [probe file] [first n pairs] (test-retest of the sorting decisions under repeated rendering),
sortframes [probe file] [label=run:pairs ...] (frames encoded as rendered against frames compressed as in the datasets),
sortmatched [runs] (closed-loop sorting with compressed frames against the runs with frames as rendered),
sortmatchedlogits [probe file] [runs] (stop logits of the closed loop with compressed frames against the probe's renders),
relrender [probe file] (relational decisions on repeated renders, as rendered and compressed)."""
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
             ("\\quad + P + G + D + R + S", "sort_m3_s0"), ("\\quad + P + G + D + R + N", "sort_m5_s0"),
             ("\\quad + P + G + D + R + S + N", "sort_m4_s0"),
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


def sort_cols(run, split):
    """The nine columns of the offline sorting table for one run."""
    r = load(R / run / f"eval_{split}.json")
    a, h, n, ff = r["informative"]["all"], r["informative"]["held_out"], r["no_demo"]["all"], r["first_frame"]
    sx = ff["swap_exclusive"]; fs = sort_first(run, split)
    return [a["pick_valid"], a["episode_ok_set"], h["episode_ok_set"], n["episode_ok_set"], fs["own"]["object"], fs["own"]["bin"],
            ff["no_demo"], sx["follow"], sx["keep"]]


def sortseeds(split="test", *runs):
    """Offline sorting over training seeds of one model: the columns of `sort` as mean over the given runs, with the
    sample standard deviation, the range and the per-seed values as comments. Runs without an evaluation are skipped."""
    have = [run for run in runs if load(R / run / f"eval_{split}.json") is not None]
    cols = np.array([sort_cols(run, split) for run in have])
    print(" & ".join([f"{len(have)} seeds"] + [f(float(x)) for x in cols.mean(0)]) + r" \\")
    if len(have) > 1:
        print("% sd:    " + " & ".join(f"{x:.3f}" for x in cols.std(0, ddof=1)))
        print("% range: " + " & ".join(f"{lo:.2f}-{hi:.2f}" for lo, hi in zip(cols.min(0), cols.max(0))))
    for run, c in zip(have, cols):
        r = load(R / run / f"eval_{split}.json"); by = {}
        for row_ in load(R / run / f"eval_{split}_rows.json")["rows"]:
            by.setdefault(row_["pair"], []).append(row_)
        errs = [first_error(rs) for rs in by.values()]
        print(f"% {run} (best step {r['step']}): " + " & ".join(f"{x:.3f}" for x in c) + f"; first errors { {k: errs.count(k) for k in sorted(set(errs))} }")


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
        print(" & ".join([name] + [f(x) for x in sort_cols(run, split)]) + r" \\")
        cfg = load(R / run / "config.json") or {}
        print(f"% {run}: best step {r['step']} of {cfg.get('steps')}, n pairs {a['n_pairs']}, held-out pairs {h.get('n_pairs')}, step right {f(a['step_ok_set'])}, "
              f"stop acc {f(a['stop_acc'])}, first decision right {f(ff['informative'])} (held out {f(ff['informative_held_out'])}), no-demo valid next {f(n['pick_valid'])}, "
              f"swaps {ff['swap']['n']} (follow {f(ff['swap']['follow'])}, keep {f(ff['swap']['keep'])}), exclusive {sx['n']}; "
              f"swapped rule sorts something in {fs['swap']['n']}: object {f(fs['swap']['object'])}, bin given object {f(fs['swap']['bin'])}; "
              f"sorts nothing in {fs['swap']['n_empty']}: stops in {fs['swap']['stop_empty']}")


def sort2(split_a="test", split_b="test2", *seed_groups):
    """The sorting models on two test splits side by side: episodes right and episodes right with held-out rules on
    both, then for split_b the first-decision object and bin and the swapped-demonstration columns. split_b is the
    split generated after the last model change (sort_test2). Extra arguments are comma-separated runs of one model
    (training seeds), printed as a mean row after the table."""
    def cells(run):
        a, b = sort_cols(run, split_a), sort_cols(run, split_b)
        return [a[1], b[1], a[2], b[2], b[4], b[5], b[7], b[8]]
    for name, run in SORT_RUNS:
        if load(R / run / f"eval_{split_b}.json") is None or load(R / run / f"eval_{split_a}.json") is None:
            print(f"% {name}: missing an evaluation of {run}"); continue
        rb = load(R / run / f"eval_{split_b}.json")
        print(" & ".join([name] + [f(x) for x in cells(run)]) + r" \\")
        print(f"% {run}: {split_b} pairs {rb['informative']['all']['n_pairs']}, held-out pairs {rb['informative']['held_out'].get('n_pairs')}, step {rb['step']}")
    for group in seed_groups:
        runs = [r for r in group.split(",") if load(R / r / f"eval_{split_b}.json") is not None]
        c = np.array([cells(r) for r in runs])
        print(" & ".join([f"{len(runs)} seeds ({group})"] + [f(float(x)) for x in c.mean(0)]) + r" \\")
        print("% range: " + " & ".join(f"{lo:.2f}-{hi:.2f}" for lo, hi in zip(c.min(0), c.max(0))))
        for r, row_ in zip(runs, c):
            print(f"% {r}: " + " & ".join(f"{x:.3f}" for x in row_))


def sortsplits(*seed_groups, splits=("test", "test2", "test3", "held")):
    """Episodes right for every sorting model on every evaluation split: the first test split (used for the error
    analysis behind S and N), the second and third (rendered later: seeds 4 and 6) and the split with held-out rules
    only (seed 5); then the three ordinary splits together (95% Wilson interval as a comment) and, on the second split,
    the first decision (object, bin given the object) and the swapped demonstration (follows, keeps). Extra arguments
    are comma-separated runs of one model (training seeds), printed as mean rows with the per-seed values as comments."""
    def counts(run):
        out = []
        for sp in splits:
            e = load(R / run / f"eval_{sp}.json")
            if e is None: return None
            a = e["informative"]["all"]; out.append((round(a["episode_ok_set"] * a["n_pairs"]), a["n_pairs"]))
        return out
    def row(name, cs, runs):   # cs: list over runs of the per-split counts
        k = np.array([[c[0] for c in run] for run in cs], float); n = np.array([c[1] for c in cs[0]], float)
        rate = (k / n).mean(0)
        ord_k, ord_n = k[:, :3].sum(1), n[:3].sum()
        cell = f(float((ord_k / ord_n).mean()))
        extra = np.array([[sort_cols(r, "test2")[i] for i in (4, 5, 7, 8)] for r in runs]).mean(0)   # first decision and swap, second split
        print(" & ".join([name] + [f(float(x)) for x in rate] + [cell] + [f(float(x)) for x in extra]) + r" \\")
        if len(cs) == 1:
            lo, hi = wilson(int(ord_k[0]), int(ord_n)); print(f"%   ordinary splits together {int(ord_k[0])}/{int(ord_n)}, Wilson {lo:.2f}-{hi:.2f}")
    for name, run in SORT_RUNS:
        c = counts(run)
        if c is None:
            print(f"% {name}: missing an evaluation of {run}"); continue
        row(name, [c], [run]); print(f"% {run}: " + ", ".join(f"{sp} {k}/{n}" for sp, (k, n) in zip(splits, c)))
    for group in seed_groups:
        cs = [(r, counts(r)) for r in group.split(",")]; cs = [(r, c) for r, c in cs if c is not None]
        row(f"{len(cs)} seeds ({group})", [c for _, c in cs], [r for r, _ in cs])
        for r, c in cs:
            print(f"% {r}: " + ", ".join(f"{sp} {k}/{n}" for sp, (k, n) in zip(splits, c)) + f"; ordinary splits {sum(k for k, _ in c[:3])}/{sum(n for _, n in c[:3])}")


def first_error(rs):
    """First wrong step of one episode (its rows from icl.eval_sort_ckpt), or "right"."""
    for r in sorted(rs, key=lambda r: r["j"]):
        if r["stop"]:
            if not r["stop_pred"]: return "no stop at the end"
        elif r["stop_pred"]: return "early stop"
        elif not r["pick_valid"]: return "wrong object"
        elif r["goal_err_set_m"] >= 0.02: return "goal off by 2 cm or more"
    return "right"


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
            err = first_error(rs)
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


def sortpicks(split="test", *runs):
    """What the model picks where it errs, from the decisions dumped by `icl.dump_sort_pointers <ckpt> <data> <run>/
    pointers_<split>.json all` (recorded frames, pair's own demonstration) and the recorded instance masks: the object
    nearest to the pick (mask centroid in that frame) is an object still to sort, one already in its bin, or one the
    rule leaves. Reported for the frames where the right decision is to stop and for those where it is to pick."""
    from PIL import Image
    pairs = [json.loads(l) for l in open(DATA / f"sort_{split}" / "index.jsonl")]

    def nearest(ex, frame, px):
        mask = np.asarray(Image.open(DATA / f"sort_{split}" / frame["overhead_mask"]))
        best = (None, 1e9)
        for n, o in ex["objects"].items():
            ids = [int(k) for k, v in frame["mask_labels"].items() if f"/World/Objects/{o['prim']}/" in v]
            vv, uu = np.nonzero(np.isin(mask, ids))
            if len(uu) >= 5:
                d = float(np.hypot(uu.mean() - px[0], vv.mean() - px[1]))
                if d < best[1]: best = (n, d)
        return best

    for run in runs or ("sort_m2_s0",):
        d = load(R / run / f"pointers_{split}.json")
        if d is None:
            print(f"% {run}: no pointers_{split}.json"); continue
        rows = load(R / run / f"eval_{split}_rows.json"); agree = [0, 0]
        ref = {(r["pair"], r["j"]): r["stop_pred"] for r in rows["rows"]} if rows else {}
        at_end, before, far = {}, {}, 0
        for i, rec in d["pairs"].items():
            ex = pairs[int(i)]["execution"]; order = ex["order"]
            sorted_types = {(o["colour"], o["kind"]) for o in ex["objects"].values() if o["outcome"] != "leave"}
            for fr in rec["frames"]:
                j = fr["j"]; end = j == len(order)
                if (int(i), j) in ref:
                    agree[0] += fr["stop"] == ref[(int(i), j)]; agree[1] += 1
                tab = at_end if end else before
                if fr["stop"]:
                    kind = "stops"
                else:
                    n, dist = nearest(ex, ex["frames"][j], fr["pick_px"]); far += dist > 2 * d["patch_px"]
                    o = ex["objects"][n]
                    if n in order[:j]: kind = "an object already in its bin"
                    elif o["outcome"] != "leave": kind = "an object still to sort"
                    else:
                        col = any(c == o["colour"] for c, _ in sorted_types); size = any(k == o["kind"] for _, k in sorted_types)
                        kind = "a left object: " + ("colour of a sorted type" if col else "other colour") + ", " + ("size of a sorted type" if size else "other size")
                tab[kind] = tab.get(kind, 0) + 1
        fmt = lambda t: ", ".join(f"{k} {v}" for k, v in sorted(t.items(), key=lambda kv: -kv[1]))
        print(f"% {run} ({split}, {len(d['pairs'])} episodes, fp32 on the CPU; stop decision agrees with eval_{split}_rows in {agree[0]}/{agree[1]} frames)")
        print(f"%   right decision is to pick ({sum(before.values())} frames): {fmt(before)}")
        print(f"%   right decision is to stop ({sum(at_end.values())} frames): {fmt(at_end)}")
        print(f"%   picks farther than two patches from every object: {far}")


def sortstoprule(*runs):
    """Could the stop decision be read from the pick evidence? From the decision dumps of the validation and test
    splits (<run>/pointers_{val,test}.json, written by icl.dump_sort_pointers ... all): how well the evidence (the
    log-sum-exp of the pick logits, or their maximum) separates the frames where an object is still to sort from the
    frames where the episode is over (AUC), and the test episodes that are right when the model's stop head is
    replaced by a threshold on the evidence (threshold chosen on validation), next to the model's own stop head and
    to a perfect stop decision. Steps are scored as in train_sort.evaluate (valid pick, goal within 2 cm, right stop)."""
    def frames(d):
        out = []
        for i, rec in d["pairs"].items():
            K = len(rec["exec_order"])
            for fr in rec["frames"]:
                out.append((int(i), fr["j"] == K, fr, rec["held_out"]))
        return out

    def auc(fs, key):
        a = np.array([fr[key] for _, end, fr, _ in fs if not end]); b = np.array([fr[key] for _, end, fr, _ in fs if end])
        return float(((a[:, None] > b[None, :]).sum() + 0.5 * (a[:, None] == b[None, :]).sum()) / (len(a) * len(b)))

    def episodes(fs, stop_fn, held=None):
        ok = {}
        for i, end, fr, h in fs:
            if held is not None and h != held: continue
            st = stop_fn(end, fr)
            good = st if end else (not st and fr["pick_valid"] and fr["goal_err_set_m"] < 0.02)
            ok[i] = ok.get(i, True) and good
        return sum(ok.values()), len(ok)

    for run in runs or ("sort_m2_s0",):
        dv, dt = load(R / run / "pointers_val.json"), load(R / run / "pointers_test.json")
        if dv is None or dt is None or "pick_lse" not in next(iter(dt["pairs"].values()))["frames"][0]:
            print(f"% {run}: decision dumps with the pick evidence missing"); continue
        fv, ft = frames(dv), frames(dt)
        print(f"% {run}: frames val {len(fv)} ({sum(e for _, e, _, _ in fv)} final), test {len(ft)} ({sum(e for _, e, _, _ in ft)} final)")
        own = lambda end, fr: fr["stop"]
        k, n = episodes(ft, own); kp, _ = episodes(ft, lambda end, fr: end)
        kh, nh = episodes(ft, own, held=True); kph, _ = episodes(ft, lambda end, fr: end, held=True)
        acc = lambda fs, fn: float(np.mean([fn(end, fr) == end for _, end, fr, _ in fs]))
        print(f"%   own stop head: stop decision right in {acc(ft, own):.3f} of test frames, episodes right {k}/{n} ({k / n:.2f}), held-out {kh}/{nh} ({kh / nh:.2f})")
        print(f"%   perfect stop decision: episodes right {kp}/{n} ({kp / n:.2f}), held-out {kph}/{nh} ({kph / nh:.2f})")
        for key in ("pick_lse", "pick_max"):
            vals = np.sort(np.unique([fr[key] for _, _, fr, _ in fv])); cands = (vals[1:] + vals[:-1]) / 2
            accs = [acc(fv, lambda end, fr, t=t: fr[key] < t) for t in cands]
            best = float(cands[int(np.argmax(accs))])
            rule = lambda end, fr: fr[key] < best
            kt, _ = episodes(ft, rule); kth, _ = episodes(ft, rule, held=True)
            lo, hi = wilson(kt, n)
            print(f"%   threshold on {key}: AUC val {auc(fv, key):.3f}, test {auc(ft, key):.3f}; threshold {best:.2f} (val stop accuracy {max(accs):.3f}); "
                  f"test: stop decision right {acc(ft, rule):.3f}, episodes right {kt}/{n} ({kt / n:.2f}, {lo:.2f}--{hi:.2f}), held-out {kth}/{nh} ({kth / nh:.2f})")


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


def sortclosedcmp(*runs):
    """Closed-loop sorting for several models side by side: per control, episodes, then success (Wilson interval) and
    the share of episodes that moved exactly the right set of objects for every run; the rule switch counts pairs
    (both executions succeed; right set in both). The scripted ceiling is the first run's (same episodes for all)."""
    runs = runs or ("sort_m1_s0", "sort_m2_s0")
    names = {"informative": "Informative demonstration", "switch": "Rule switch (pairs)", "final_only": "Final image only",
             "no_demo": "No demonstration", "wrong_demo": "Demonstration of another rule"}
    found = {}
    for run in runs:
        found[run] = {}
        for fn in ("eval_sort_main_seed100.json", "eval_sort_switch_seed400.json", "eval_sort_controls_seed200.json"):
            d = load(R / run / fn)
            if d:
                found[run].update(d["summary"])
    for m, name in names.items():
        ns = {found[r][m]["n"] for r in runs if m in found[r]}
        cells = [name, "/".join(str(n) for n in sorted(ns)) if ns else "--"]
        for r in runs:
            if m not in found[r]:
                cells += ["--", "--"]; continue
            sm = found[r][m]; lo, hi = sm["wilson95"]
            cells += [f"{sm['rate']:.2f} ({max(lo, 0.0):.2f}--{hi:.2f})", f(sm["correct_object_set"])]
        print(" & ".join(cells) + r" \\")
    sc = next((found[r]["scripted"] for r in runs if "scripted" in found[r]), None)
    if sc:
        lo, hi = sc["wilson95"]
        print(f"Scripted ceiling (true decisions) & {sc['n']} & \\multicolumn{{{2 * len(runs)}}}{{c}}{{{sc['rate']:.2f} ({lo:.2f}--{hi:.2f})}} \\\\")
    for r in runs:
        for m in names:
            if m in found[r]:
                sm = found[r][m]
                print(f"% {r} {m}: {sm['success']}/{sm['n']}, reasons {sm['reasons']}"
                      + (f", own demonstration {sm.get('half_a_success'):.2f}, other rule {sm.get('half_b_success'):.2f}, right set under the other rule {sm.get('half_b_correct_set'):.2f}" if m == "switch" else "")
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
        wb = sum(r[h]["verdict"]["wrong_bin"] > 0 for r in eps for h in "ab")
        print(" & ".join([names.get(run, run), str(n), f"{k / n:.2f}", f"{lo:.2f}--{hi:.2f}", f"{ka / n:.2f}", f"{kb / n:.2f}",
                          f(float(np.mean([r["b"]["correct_set"] for r in eps]))), str(wb)]) + r" \\")
        print(f"% {run}: both {k}/{n}, own demonstration {ka}/{n} {sm.get('half_a_reasons')}, other rule {kb}/{n} {sm.get('half_b_reasons')}, "
              f"pairs with no decision shared by the two rules {sum(r['shared_decisions'] == 0 for r in eps)}, "
              f"executions with an object in the wrong bin {wb}/{2 * n} (as the reason of failure: {sum(r[h]['verdict']['reason'] == 'wrong_bin' for r in eps for h in 'ab')})")


def sortstops(split="test", *runs):
    """Where the stop decision errs (per-step rows of icl.eval_sort_ckpt, recorded frames, own demonstration): early
    stops by the number of objects still to sort in that frame, and final frames without a stop by the number of
    objects that the rule leaves in the scene and by rule family. Several comma-separated splits are pooled."""
    from collections import Counter
    splits = split.split(",")
    pairs = {sp: [json.loads(l) for l in open(DATA / f"sort_{sp}" / "index.jsonl")] for sp in splits}
    for run in runs or ("sort_m4_s0",):
        early, frames, miss, fam, famtot, leave_n, leave_tot, n = Counter(), Counter(), 0, Counter(), Counter(), Counter(), Counter(), 0
        for sp in splits:
            d = load(R / run / f"eval_{sp}_rows.json")
            if d is None:
                print(f"% {run}: no rows for {sp}"); continue
            by = {}
            for r in d["rows"]:
                by.setdefault(r["pair"], []).append(r)
            for pid, rs in by.items():
                rs = sorted(rs, key=lambda r: r["j"]); k = len(rs) - 1; n += 1; pr = pairs[sp][pid]
                nl = sum(o["outcome"] == "leave" for o in pr["execution"]["objects"].values()); leave_tot[nl] += 1; famtot[pr["family"]] += 1
                for r in rs[:-1]:
                    frames[k - r["j"]] += 1; early[k - r["j"]] += bool(r["stop_pred"])
                if not rs[-1]["stop_pred"]:
                    miss += 1; fam[pr["family"]] += 1; leave_n[nl] += 1
        print(f"% {run} ({'+'.join(splits)}): early stops by objects still to sort " + ", ".join(f"{m}: {early[m]}/{frames[m]}" for m in sorted(frames))
              + f"; final frames without a stop {miss}/{n}, by objects the rule leaves " + ", ".join(f"{m}: {leave_n[m]}/{leave_tot[m]} ({leave_n[m] / leave_tot[m]:.2f})" for m in sorted(leave_tot))
              + f", by family {dict(fam)} of {dict(famtot)}")


def sortsteps(split="test,test2", *runs):
    """Does the model apply the rule to every object, or do each demonstrated step once? (rows of icl.eval_sort_ckpt,
    recorded frames, own demonstration; comma-separated splits are pooled, and all runs are added up at the end.)
    A demonstration shows one object per sorted type. Two kinds of scene separate the two readings:
    - a demonstrated type has no object in the execution scene: the right decision on the final frame is still to
      stop ("no stop" = the model goes on), tabulated by the number of demonstrated types and of those missing;
    - the scene holds a second object of a demonstrated type: with one object left to sort the right decision is to
      pick it ("early stop" = the model stops), tabulated by whether that last object is a second one of its type.
    Also the share of episodes right by whether the scene has one object for every demonstrated type, no more."""
    splits = split.split(",")
    info = {}
    for sp in splits:
        for i, l in enumerate(open(DATA / f"sort_{sp}" / "index.jsonl")):
            pr = json.loads(l); ex = pr["execution"]; ob = ex["objects"]; order = ex["order"]
            typ = lambda n: (ob[n]["colour"], ob[n]["kind"])
            demo = sum(o != "leave" for _, _, o in pr["rule"]); here = len({typ(n) for n in order})
            info[(sp, i)] = dict(demo=demo, missing=demo - here, extra=len(order) - here, last_second=typ(order[-1]) in {typ(n) for n in order[:-1]},
                                 k=len(order), leave=len(ob) - len(order))
    tot = {}
    def add(tab, key, hit):
        for t in (tab, tot.setdefault(tab["_name"], {"_name": tab["_name"]})):
            c = t.setdefault(key, [0, 0]); c[0] += 1; c[1] += bool(hit)
    def show(label, t):
        groups = {}
        for (g, v), c in ((k, c) for k, c in t.items() if k != "_name"):
            groups.setdefault(g, []).append((v, c))
        for g in sorted(groups):
            print(f"%   {label} | {t['_name']} by {g}: " + ", ".join(f"{v}: {c[1]}/{c[0]} ({c[1] / c[0]:.2f})" for v, c in sorted(groups[g], key=lambda x: x[0])))
    for run in runs or ("sort_m4_s0",):
        miss, early, right = {"_name": "no stop on the final frame"}, {"_name": "early stop with one object left"}, {"_name": "episode right"}
        for sp in splits:
            d = load(R / run / f"eval_{sp}_rows.json")
            if d is None:
                print(f"% {run}: no rows for {sp}"); continue
            by = {}
            for r in d["rows"]:
                by.setdefault(r["pair"], []).append(r)
            for pid, rs in by.items():
                v = info[(sp, pid)]; rs = sorted(rs, key=lambda r: r["j"])
                add(miss, ("demonstration steps minus objects to sort", v["demo"] - v["k"]), not rs[-1]["stop_pred"])
                add(early, ("demonstration steps minus objects to sort", v["demo"] - v["k"]), rs[-2]["stop_pred"])
                add(right, ("demonstration steps minus objects to sort", v["demo"] - v["k"]), first_error(rs) == "right")
                add(miss, ("demonstrated types missing in the scene", v["missing"]), not rs[-1]["stop_pred"])
                add(miss, ("(demonstration steps, objects to sort)", (v["demo"], v["k"])), not rs[-1]["stop_pred"])
                add(early, ("(demonstration steps, objects to sort)", (v["demo"], v["k"])), rs[-2]["stop_pred"])
                add(miss, ("(demonstrated types, missing)", (v["demo"], v["missing"])), not rs[-1]["stop_pred"])
                add(miss, ("(missing, objects the rule leaves)", (v["missing"], v["leave"])), not rs[-1]["stop_pred"])
                add(early, ("last object is a second one of its type", v["last_second"]), rs[-2]["stop_pred"])
                add(early, ("(second of its type, objects to sort)", (v["last_second"], v["k"])), rs[-2]["stop_pred"])
                plain = v["missing"] == 0 and v["extra"] == 0
                add(right, ("one object for every demonstrated type and no more", plain), first_error(rs) == "right")
                add(right, ("(missing types > 0, second objects > 0)", (v["missing"] > 0, v["extra"] > 0)), first_error(rs) == "right")
        print(f"% {run} ({'+'.join(splits)})")
        for t in (miss, early, right):
            show(run, t)
    if len(runs) > 1:
        print(f"% all {len(runs)} runs together ({'+'.join(splits)})")
        for t in tot.values():
            show("together", t)


def sortphysdemo(run="sort_m4_s0", *fns):
    """Sorting with a demonstration that the scripted expert executed under physics, against the rendered one, on the
    same episodes (scripts/eval_sort.py --modes informative,physics_demo). Several result files (episode seeds) are
    pooled; default: every eval_sort_physdemo_seed*.json of the run with 10 or more episodes."""
    files = [R / run / fn for fn in fns] or sorted(R.glob(f"{run}/eval_sort_physdemo_seed*.json"))
    a, b, used = [], [], []
    for fp in files:
        d = load(fp)
        if d is None or "physics_demo" not in d.get("episodes", {}) or len(d["episodes"]["physics_demo"]) < 10: continue
        x, y = d["episodes"]["informative"], d["episodes"]["physics_demo"]
        assert [e["ep"] for e in x] == [e["ep"] for e in y]
        a += x; b += y; used.append(f"{fp.name} ({len(x)})")
    if not a:
        print(f"% {run}: no executed-demonstration results"); return
    sa = [e["verdict"]["success"] for e in a]; sb = [e["verdict"]["success"] for e in b]; dv = [e["demo_verdict"]["success"] for e in b]
    oa = sum(x and not y for x, y in zip(sa, sb)); ob = sum(y and not x for x, y in zip(sa, sb))
    from collections import Counter
    for name, eps, ok in (("Rendered demonstration", a, sa), ("Demonstration executed under physics", b, sb)):
        lo, hi = wilson(sum(ok), len(ok))
        print(f"{name} & {len(ok)} & {f(sum(ok) / len(ok))} ({f(lo)}--{f(hi)}) & {f(float(np.mean([e['correct_set'] for e in eps])))} \\\\   % {sum(ok)}/{len(ok)}, reasons {dict(Counter(e['verdict']['reason'] for e in eps))}")
    print(f"% {run}: {', '.join(used)}; only rendered {oa}, only executed {ob}, exact McNemar p = {mcnemar(oa, ob):.3f}; the expert's own demonstration succeeds in {sum(dv)}/{len(dv)}"
          f"; after a successful demonstration {sum(y for y, v in zip(sb, dv) if v)}/{sum(dv)}")


def sortevidence(split="test,test2", *runs):
    """Which part of the stop decision moves with the counts? From the decision dumps (icl.dump_sort_pointers). With
    joint_stop the stop logit is head - logsumexp(pick logits): the head output and the pick evidence are tabulated on
    the final frames by demonstration steps minus objects sorted, and on the frames where an object is left by objects
    sorted minus demonstration steps. For the final frames where the model goes on: does the picked object share the
    size or the colour of the demonstrated object it matches (largest step weight), and is that step one whose type
    has no object in the scene more often than chance?"""
    for run in runs or ("sort_m4_s0",):
        fin, pick, wrong = {}, {}, []
        for sp in split.split(","):
            d = load(R / run / f"pointers_{sp}.json")
            if d is None:
                print(f"% {run}: no pointers_{sp}.json"); continue
            pairs = [json.loads(l) for l in open(DATA / f"sort_{sp}" / "index.jsonl")]
            typ = lambda o: (o["colour"], o["kind"])
            for i, rec in d["pairs"].items():
                pr = pairs[int(i)]; ex = pr["execution"]; ob = ex["objects"]; k = len(ex["order"]); dob = pr["demo"]["objects"]; dord = pr["demo"]["order"]; D = len(dord)
                here = {typ(o) for o in ob.values()}
                for fr in rec["frames"]:
                    j = fr["j"]; head = fr["stop_logit"] + fr["pick_lse"]
                    if j < k:
                        pick.setdefault(j - D, []).append((fr["stop"], fr["pick_lse"], head))
                        continue
                    fin.setdefault(D - k, []).append((not fr["stop"], fr["pick_lse"], head))
                    if not fr["stop"] and fr.get("step_weights") and fr.get("pick_obj") in ob:
                        w = fr["step_weights"]; st = int(np.argmax(w)); t = typ(dob[dord[st]]); o = ob[fr["pick_obj"]]
                        miss = [typ(dob[n]) not in here for n in dord]
                        wrong.append((o["kind"] == t[1], o["colour"] == t[0], miss[st], sum(miss) / D, fr["pick_obj"] in ex["order"]))
        print(f"% {run} ({split}): final frames by demonstration steps minus objects sorted")
        for kx in sorted(fin):
            v = np.array(fin[kx], float); print(f"%   {kx:+d}: {len(v)} frames, goes on {v[:, 0].mean():.2f}, pick evidence {v[:, 1].mean():.2f}, stop head {v[:, 2].mean():.2f}")
        print(f"% {run}: frames with an object left by objects sorted minus demonstration steps")
        for kx in sorted(pick):
            v = np.array(pick[kx], float); print(f"%   {kx:+d}: {len(v)} frames, stops {v[:, 0].mean():.2f}, pick evidence {v[:, 1].mean():.2f}, stop head {v[:, 2].mean():.2f}")
        if wrong:
            wv = np.array(wrong, float); inf = wv[(wv[:, 3] > 0) & (wv[:, 3] < 1)]
            print(f"% {run}: {len(wv)} final frames where the model goes on; the picked object has the size of the matched demonstrated object in {int(wv[:, 0].sum())}, "
                  f"its colour in {int(wv[:, 1].sum())}, either in {int(((wv[:, 0] + wv[:, 1]) > 0).sum())}; already in a bin {int(wv[:, 4].sum())}; "
                  f"matched step shows a type with no object in the scene in {int(inf[:, 2].sum())}/{len(inf)} (by chance {inf[:, 3].sum():.1f})")


def sortclosedcount(*runs, fn="eval_sort_main_seed100.json"):
    """Closed-loop sorting failures by the number of demonstration steps minus the number of objects to sort. The
    result files do not record the demonstration, so the episodes are regenerated from the seed (the task generator
    needs no simulator) and checked against the stored instruction and object counts."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    from openarm_isaac import sorting as S
    from collections import Counter
    for run in runs or ("sort_m1_s0", "sort_m2_s0", "sort_m4_s0"):
        d = load(R / run / fn)
        if d is None:
            print(f"% {run}: no {fn}"); continue
        es = d["episodes"]["informative"]; rng = np.random.default_rng(d["seed"]); tab = {}; same = 0
        for e in es:
            demo, ex = S.sample_sorting_pair(rng)
            same += e["instruction"] == ex.instruction() and e["n_sortable"] == len(ex.order) and e["n_objects"] == len(ex.objects)
            g = int(np.sign(len(demo.order) - len(ex.order)))
            c = tab.setdefault(g, Counter()); c["n"] += 1; c[e["verdict"]["reason"]] += 1
        assert same == len(es), f"{run}: only {same}/{len(es)} episodes regenerated identically (the run drew more than one task per episode?)"
        name = {-1: "more objects to sort than demonstration steps", 0: "as many", 1: "more demonstration steps than objects to sort"}
        print(f"% {run} ({fn}, {len(es)} episodes regenerated identically): " + "; ".join(
            f"{name[g]}: {c['n']} episodes, {c['success']} complete, {c['missed_object']} leave an object unsorted, {c['moved_leave']} move an object that should stay, "
            f"{c['n'] - c['success'] - c['missed_object'] - c['moved_leave']} other" for g, c in sorted(tab.items())))


def sortprior(split="test,test2,test3,held", *runs):
    """The stop errors beside what the two counts say in the training samples. Cell = (steps of the demonstration,
    objects already sorted in the frame). From runs/sort_label_prior_train.json (icl.sort_label_prior: labels only)
    the share of training samples of the cell whose label is stop; from the rows of icl.eval_sort_ckpt (recorded
    frames, own demonstration; splits pooled, runs added up) the frames of the cell where the right decision is to
    pick and the model stops, and those where it is to stop and the model goes on. Last lines: rank correlation of
    the two error rates with the training share over the cells that have both kinds of frame."""
    prior = load(R / "sort_label_prior_train.json")
    if prior is None:
        print("% no runs/sort_label_prior_train.json (python -m icl.sort_label_prior ../data/sort_train ../runs/sort_label_prior_train.json)"); return
    pc = prior["training"]["cells"]; splits = split.split(",")
    demo = {(sp, i): sum(o != "leave" for _, _, o in json.loads(l)["rule"]) for sp in splits for i, l in enumerate(open(DATA / f"sort_{sp}" / "index.jsonl"))}
    cells = {}
    for run in runs or ("sort_m4_s0",):
        for sp in splits:
            d = load(R / run / f"eval_{sp}_rows.json")
            if d is None:
                print(f"% {run}: no rows for {sp}"); continue
            for r in d["rows"]:
                c = cells.setdefault((demo[(sp, r["pair"])], r["j"]), [0, 0, 0, 0])   # pick frames, wrong stops, stop frames, missing stops
                if r["stop"]: c[2] += 1; c[3] += not r["stop_pred"]
                else: c[0] += 1; c[1] += bool(r["stop_pred"])
    rate = lambda k, n: "--" if n == 0 else f(k / n)
    for (D, j), c in sorted(cells.items()):
        pr = pc.get(f"{D},{j}")
        print(f"{D} & {j} & {f(pr[1]) if pr else '--'} & {c[0]} & {rate(c[1], c[0])} & {c[2]} & {rate(c[3], c[2])} \\\\")
    def spearman(x, y):
        rk = lambda v: np.argsort(np.argsort(v)).astype(float)
        return float(np.corrcoef(rk(np.array(x)), rk(np.array(y)))[0, 1])
    both = [(pc[f"{D},{j}"][1], c[1] / c[0], c[3] / c[2]) for (D, j), c in sorted(cells.items()) if c[0] >= 20 and c[2] >= 20 and f"{D},{j}" in pc]
    print(f"% runs {' '.join(runs)} on {'+'.join(splits)}; training samples: stop is the label in {prior['training']['stop_share']:.3f}, the cell alone gives the label in {prior['training']['cell_only_accuracy']:.3f} "
          f"({prior['execution_scenes_only']['cell_only_accuracy']:.3f} without the demonstration scenes as queries)")
    print(f"% {len(both)} cells with 20 or more frames of both kinds: rank correlation of the training share of stop with the wrong stops {spearman([b[0] for b in both], [b[1] for b in both]):.2f}, "
          f"with the missing stops {spearman([b[0] for b in both], [b[2] for b in both]):.2f}")
    tot = np.array(list(cells.values())).sum(0)
    print(f"% all cells: wrong stops {tot[1]}/{tot[0]} ({tot[1] / tot[0]:.3f}), missing stops {tot[3]}/{tot[2]} ({tot[3] / tot[2]:.3f})")


def sortstaycheck(split="test", *runs):
    """What the stay pointer and its gate do (decision dumps of icl.dump_sort_pointers for a model with
    stay_pointer; several splits, separated by commas, are pooled). Pointer: share of the objects the demonstration
    left that have a marked patch (probability above 0.5) within one and a half patches of their projected centre,
    and share of the marked patches that lie that close to such an object. Gate: for every object of the scene that
    has not been moved, in every recorded frame, whether its match with the moved demonstration objects exceeds its
    match with the left ones; objects to sort, objects that stay and half-match a moved object (one feature in
    common), and the other objects that stay. Final frames: where the model goes on, what it picks and what the gate
    says about it; then the pick logit of the object with the highest one among those left, in its parts: match with
    the moved objects, gate log sigmoid(match with moved - match with left), and the rest (the read of the query
    token after cross-attention). The stop head's output is the recorded stop logit plus the log-sum-exp of the pick
    logits."""
    from collections import Counter
    typ = lambda o: (o["colour"], o["kind"]); lsig = lambda x: -float(np.log1p(np.exp(-x)))
    halves = lambda t, moved: [m for m in moved if (t[0] == m[0]) != (t[1] == m[1])]
    for run in runs:
        recs = []; missing = []
        for sp in split.split(","):
            d = load(R / run / f"pointers_{sp}.json")
            if d is None or "stay_pointer_px" not in next(iter(d["pairs"].values()))["frames"][0]:
                missing.append(sp); continue
            pairs = [json.loads(l) for l in open(DATA / f"sort_{sp}" / "index.jsonl")]
            recs += [(pairs[int(i)], rec, d["patch_px"]) for i, rec in d["pairs"].items()]
        if missing: print(f"% {run}: no dump with the stay pointer for {','.join(missing)}")
        if not recs: continue
        found = [0, 0]; clean = [0, 0]; gate = {}; go = []; stops = []; rows = []; per = {}
        shares = lambda t, hm: "none" if not hm else ("colour" if all(m[0] == t[0] for m in hm) else "size" if all(m[1] == t[1] for m in hm) else "colour and size")
        for pr, rec, patch in recs:
            tol = 1.5 * patch; fr0 = rec["frames"][0]; ob = pr["execution"]["objects"]; dm = pr["demo"]["objects"]
            moved = [typ(dm[n]) for n in pr["demo"]["order"]]; left_t = [typ(o) for n, o in dm.items() if n not in pr["demo"]["order"]]
            left = np.array(rec["demo_left_px"], float).reshape(-1, 2); marked = np.array(fr0["stay_pointer_px"], float).reshape(-1, 2)
            dist = np.linalg.norm(left[:, None] - marked[None], axis=-1) if len(left) and len(marked) else np.zeros((len(left), len(marked)))
            found[0] += len(left); found[1] += int((dist.min(1) <= tol).sum()) if len(marked) else 0
            clean[0] += len(marked); clean[1] += int((dist.min(0) <= tol).sum()) if len(left) else 0
            for fr in rec["frames"]:
                for n, v in fr["objects"].items():
                    kind = "to sort" if v["outcome"] != "leave" else ("stays, half match" if halves(typ(ob[n]), moved) else "stays, no half match")
                    gate.setdefault(kind, []).append(v["move_match"] - v["stay_match"])
            fr = rec["frames"][-1]
            if any(v["outcome"] != "leave" for v in fr["objects"].values()): continue   # not a final frame
            more = len(pr["demo"]["order"]) > len(rec["exec_order"])
            for n, v in fr["objects"].items():   # every object left on the table in the final frame, by what it shares with moved objects
                a = per.setdefault(shares(typ(ob[n]), halves(typ(ob[n]), moved)), dict(n=0, picked=0, m=[], dif=[]))
                a["n"] += 1; a["picked"] += (not fr["stop"]) and fr["pick_obj"] == n; a["m"].append(v["move_match"]); a["dif"].append(v["move_match"] - v["stay_match"])
            if fr["stop"]: stops.append(fr["stop_logit"])
            else:
                v = fr["objects"].get(fr["pick_obj"]); t = typ(ob[fr["pick_obj"]]) if fr["pick_obj"] in ob else None; hm = halves(t, moved) if t else []
                share = shares(t, hm) if t else "none"
                go.append(dict(half=bool(hm), left=t in left_t, gate=None if v is None else v["move_match"] - v["stay_match"], stop=fr["stop_logit"], more=more, share=share,
                               hues=" / ".join(sorted((t[0], hm[0][0]))) if share == "size" and len(hm) == 1 else None))
            if fr["objects"]:
                n, v = max(fr["objects"].items(), key=lambda kv: kv[1]["pick_logit"]); g = lsig(v["move_match"] - v["stay_match"])
                rows.append(dict(go=not fr["stop"], half=bool(halves(typ(ob[n]), moved)), m=v["move_match"], s=v["stay_match"], g=g, b=v["pick_logit"] - v["move_match"] - g,
                                 h=fr["stop_logit"] + fr["pick_lse"], pl=v["pick_logit"], cell=int(np.sign(len(pr["demo"]["order"]) - len(rec["exec_order"])))))
        print(f"% {run} on {split} ({len(recs)} pairs): left demonstration objects with a marked patch {found[1]}/{found[0]} ({found[1] / max(found[0], 1):.3f}); "
              f"marked patches on a left object {clean[1]}/{clean[0]} ({clean[1] / max(clean[0], 1):.3f})")
        for kind in ("to sort", "stays, half match", "stays, no half match"):
            g = np.array(gate.get(kind, [0.0]))
            print(f"%   {kind}: {len(g)} object frames, match with the moved objects above the match with the left ones in {f(float((g > 0).mean()))}, median difference {np.median(g):+.1f}")
        gs = [g["gate"] for g in go if g["gate"] is not None]; sh = Counter(g["share"] for g in go)
        print(f"%   final frames: the model stops in {len(stops)} and goes on in {len(go)}: the picked object is a half match in {sum(g['half'] for g in go)}, "
              f"its type is among the left demonstration objects in {sum(g['left'] for g in go)}, it matches the left objects better than the moved ones in {sum(x < 0 for x in gs)} of {len(gs)} "
              f"(median difference {np.median(gs) if gs else float('nan'):+.1f}), the demonstration has more steps than the scene has objects to sort in {sum(g['more'] for g in go)}")
        print(f"%   the picked half match shares with moved objects: only the colour {sh['colour']}, only the size {sh['size']}, the colour with one and the size with another {sh['colour and size']}, nothing {sh['none']}; "
              f"colour pairs where one moved object shares the size: {dict(Counter(g['hues'] for g in go if g['hues']).most_common(6))}")
        print("%   objects left on the table in the final frames, by what they share with moved demonstration objects: " + "; ".join(
            f"{name} {a['picked']}/{a['n']} picked ({a['picked'] / a['n']:.3f}), match with moved {np.median(a['m']):+.1f}, minus match with left {np.median(a['dif']):+.1f}"
            for key, name in (("none", "nothing"), ("colour", "only the colour"), ("size", "only the size"), ("colour and size", "the colour with one and the size with another"))
            for a in [per.get(key)] if a))
        if rows:
            hs = [x["h"] for x in rows]
            print(f"%   stop head over the {len(rows)} final frames with an object left on the table: median {np.median(hs):+.1f}, from {min(hs):+.1f} to {max(hs):+.1f}; object with the highest pick logit (medians):")
            for name, sel in (("the model goes on", lambda x: x["go"]), ("the model stops, half match", lambda x: not x["go"] and x["half"]),
                              ("the model stops, no half match", lambda x: not x["go"] and not x["half"]),
                              ("half match, fewer steps than objects to sort", lambda x: x["half"] and x["cell"] < 0),
                              ("half match, as many", lambda x: x["half"] and x["cell"] == 0), ("half match, more steps", lambda x: x["half"] and x["cell"] > 0)):
                r = [x for x in rows if sel(x)]
                if r:
                    md = lambda key: float(np.median([x[key] for x in r]))
                    print(f"%     {name} ({len(r)}): pick logit {md('pl'):+.1f}; match with moved {md('m'):+.1f}, gate {md('g'):+.1f}, rest {md('b'):+.1f}; match with left {md('s'):+.1f}")



def sorthalfpick(split="test", *runs):
    """Which objects a model picks when it goes on after the last object (decision dumps of icl.dump_sort_pointers,
    any sorting model; several splits, separated by commas, are pooled). Every object that is left on the table in a
    final frame is classed by what its type shares with the types the demonstration moved: nothing, the colour with
    a moved object of another size, the size with a moved object of another colour, or the colour with one moved
    object and the size with another (a half match of both kinds). One row per run: for each class the share of
    such objects that the model picks, with the counts; then the final frames in which the model goes on and picks
    something else (an object already in a bin)."""
    typ = lambda o: (o["colour"], o["kind"])
    def share(t, moved):
        hm = [m for m in moved if (t[0] == m[0]) != (t[1] == m[1])]
        return "none" if not hm else ("colour" if all(m[0] == t[0] for m in hm) else "size" if all(m[1] == t[1] for m in hm) else "both")
    for run in runs:
        per = {k: [0, 0] for k in ("none", "colour", "size", "both")}; other = 0; finals = 0; go = 0; used = []; hue = {}
        for sp in split.split(","):
            d = load(R / run / f"pointers_{sp}.json")
            if d is None: continue
            used.append(sp); pairs = [json.loads(l) for l in open(DATA / f"sort_{sp}" / "index.jsonl")]
            for i, rec in d["pairs"].items():
                pr = pairs[int(i)]; ob = pr["execution"]["objects"]; dm = pr["demo"]["objects"]; fr = rec["frames"][-1]
                assert fr["j"] == len(rec["exec_order"]), (run, sp, i)   # the last recorded frame is the final one
                moved = [typ(dm[n]) for n in pr["demo"]["order"]]; left = [n for n in ob if n not in rec["exec_order"]]
                finals += 1; go += not fr["stop"]
                for n in left:
                    t = typ(ob[n]); kind = share(t, moved); picked = (not fr["stop"]) and fr.get("pick_obj") == n
                    a = per[kind]; a[0] += picked; a[1] += 1
                    if kind == "size":   # same size as moved objects of other colours: one count per such moved object
                        for m in moved:
                            if m[1] == t[1]:
                                h = hue.setdefault(" / ".join(sorted((t[0], m[0]))), [0, 0]); h[0] += picked; h[1] += 1
                other += (not fr["stop"]) and fr.get("pick_obj") not in left
        if not used: print(f"% {run}: no dump for {split}"); continue
        print(f"{run} & " + " & ".join(f"{f(a[0] / a[1]) if a[1] else '--'} ({a[0]}/{a[1]})" for a in per.values())
              + f" \\\\   % {'+'.join(used)}: goes on in {go} of {finals} final frames; picks an object already in a bin in {other}; columns: shares nothing, the colour only, the size only, the colour with one moved object and the size with another")
        hs = sorted(hue.items(), key=lambda kv: -kv[1][0] / kv[1][1])
        print("%   objects that share only the size, by their colour and the colour of the moved object of that size (picked/objects): " + ", ".join(f"{k} {a}/{b} ({f(a / b)})" for k, (a, b) in hs[:4])
              + f"; lowest {hs[-1][0]} {hs[-1][1][0]}/{hs[-1][1][1]}")


def _sort_eps(run, sp):
    """pair -> (every step right, an early stop, no stop after the last object, a wrong pick or goal) from the rows of one split."""
    d = load(R / run / f"eval_{sp}_rows.json")
    if d is None: return None
    by = {}
    for r in d["rows"]: by.setdefault(r["pair"], []).append(r)
    return {i: (all(r["step_ok_set"] for r in rs), any((not r["stop"]) and r["stop_pred"] for r in rs), any(r["stop"] and not r["stop_pred"] for r in rs),
                any((not r["stop"]) and (not r["stop_pred"]) and not r["step_ok_set"] for r in rs)) for i, rs in by.items()}


def sortnew(*runs, splits=("test", "test2", "test3", "held")):
    """One row per run for the table of the later sorting variants: training pairs with seen rules, episodes right on
    the first, second and third test split, on the split with held-out rules only and on the three ordinary splits
    together, then the share of all 600 episodes with an early stop and with no stop after the last object, and the
    share of them that the model gets right without a demonstration (the no_demo evaluation of icl.eval_sort_ckpt). A
    comma-separated group of runs (training seeds) gives a mean row with the per-run counts as comments."""
    for group in runs:
        rs = [r for r in group.split(",") if all(load(R / r / f"eval_{sp}_rows.json") is not None for sp in splits)]
        if not rs:
            print(f"% {group}: evaluations missing"); continue
        rows, notes = [], []
        for r in rs:
            eps = [_sort_eps(r, sp) for sp in splits]
            ok = [sum(v[0] for v in e.values()) for e in eps]; n = [len(e) for e in eps]
            early = sum(v[1] for e in eps for v in e.values()); miss = sum(v[2] for e in eps for v in e.values()); wrong = sum(v[3] for e in eps for v in e.values())
            nd = sum(round(e["no_demo"]["all"]["episode_ok_set"] * e["no_demo"]["all"]["n_pairs"]) for e in (load(R / r / f"eval_{sp}.json") for sp in splits))
            rows.append([ok[i] / n[i] for i in range(4)] + [sum(ok[:3]) / sum(n[:3]), early / sum(n), miss / sum(n), wrong / sum(n), nd / sum(n)])
            lo, hi = wilson(sum(ok[:3]), sum(n[:3]))
            notes.append(f"% {r}: " + ", ".join(f"{sp} {k}/{m}" for sp, k, m in zip(splits, ok, n)) + f"; ordinary splits {sum(ok[:3])}/{sum(n[:3])} (Wilson {lo:.2f}-{hi:.2f}); "
                         f"episodes with an early stop {early}, without the last stop {miss}, with a wrong pick or goal {wrong}, right without a demonstration {nd} of {sum(n)}; best step {load(R / r / 'eval_test.json')['step']}")
        cfg = load(R / rs[0] / "config.json")
        seen = sum(not any(tuple(t) in HELD_OUT_SORT for t in json.loads(l)["rule"]) for l in open(DATA / Path(cfg["train_dir"]).name / "index.jsonl"))
        m = np.array(rows).mean(0)
        print(f"{group} & {min(seen, cfg.get('max_pairs') or seen)} & " + " & ".join(f(float(x)) for x in list(m[:7]) + [m[8]]) + f" \\\\   % wrong pick or goal {f(float(m[7]))}")
        print("\n".join(notes))


def sortcompare(run_a, run_b, split="test,test2,test3,held"):
    """Two sorting runs on the same evaluation episodes: episodes right for each, episodes only one of them gets
    right and the exact McNemar test, per split, over the ordinary splits and over all; then the episodes with an
    early stop, without the last stop and with a wrong pick or goal."""
    splits = split.split(","); tot = {}
    for sp in splits:
        ea, eb = _sort_eps(run_a, sp), _sort_eps(run_b, sp)
        if ea is None or eb is None:
            print(f"% {sp}: rows missing"); continue
        assert set(ea) == set(eb)
        for key in ([sp, "all splits"] + (["ordinary splits"] if sp != "held" else [])):
            t = tot.setdefault(key, np.zeros(10, int))
            for i in ea:
                a, b = ea[i], eb[i]
                t += np.array([1, a[0], b[0], a[0] and not b[0], b[0] and not a[0], a[1], b[1], a[2], b[2], 0])
                t[9] += 0
    for key, t in tot.items():
        print(f"% {key}: {run_a} {t[1]}/{t[0]} ({t[1] / t[0]:.3f}), {run_b} {t[2]}/{t[0]} ({t[2] / t[0]:.3f}); only {run_a} {t[3]}, only {run_b} {t[4]}, exact McNemar p = {mcnemar(int(t[3]), int(t[4])):.4f}; "
              f"early stops {t[5]} -> {t[6]}, missing stops {t[7]} -> {t[8]}")


def sorttokennoise(*groups, splits=("test", "test2", "test3", "held")):
    """Decisions under isotropic noise on the frozen tokens (icl.eval_token_noise -> <run>/tokennoise.json), per group
    of runs (comma-separated training seeds): episodes right without noise, and per noise level the episodes right per
    draw, the share of the episodes whose outcome differs from the one without noise and the share whose outcome
    differs between two draws. With two groups of as many runs, the runs are paired in order (seed with seed) and the
    episodes right without noise are compared over the four splits: only one of the two right, exact McNemar test."""
    gs = [g.split(",") for g in groups]
    for runs in gs:
        for r in runs:
            t = load(R / r / "tokennoise.json")
            if t is None:
                print(f"% {r}: no tokennoise.json"); continue
            print(f"% {r}: {t['right_clean']}/{t['episodes']} right without noise; " + "; ".join(
                f"noise {lv}: right per draw {v['right_per_draw']} (mean {np.mean(v['right_per_draw']):.1f}), another outcome than without noise {v['differs_from_clean']:.3f}, "
                f"two draws differ {v['two_draws_differ']:.3f}" for lv, v in t["levels"].items()))
    if len(gs) == 2 and len(gs[0]) == len(gs[1]):
        only_a = only_b = 0
        for ra, rb in zip(*gs):
            for sp in splits:
                ea, eb = _sort_eps(ra, sp), _sort_eps(rb, sp)
                assert set(ea) == set(eb)
                only_a += sum(ea[i][0] and not eb[i][0] for i in ea); only_b += sum(eb[i][0] and not ea[i][0] for i in ea)
        print(f"% without noise, runs paired in order over {', '.join(splits)}: only {groups[0]} right {only_a}, only {groups[1]} right {only_b}, "
              f"exact McNemar p = {mcnemar(only_a, only_b):.2g}")

def sortstopwhy(split="test,test2,test3,held", *runs):
    """Two checks on the stop errors that the counts of sortprior leave open (rows of icl.eval_sort_ckpt and the
    index of the split; splits pooled, runs added up).
    (a) Final frames, where the right decision is to stop: share in which the model goes on, by the number of
        demonstration steps against the number of objects to sort, and by the number of objects that must stay and
        share exactly one feature (colour or size) with an object the demonstration moved (a half match).
    (b) Frames with one object left: share in which the model stops, by (demonstration steps, objects already
        sorted) and by whether an object of the remaining object's type is already in a bin. If the model did each
        demonstrated step once, the second object of a type would be abandoned more often than a first one at
        equal counts."""
    from collections import defaultdict
    splits = split.split(","); typ = lambda o: (o["colour"], o["kind"])
    go = defaultdict(lambda: [0, 0]); early = defaultdict(lambda: [0, 0]); share = defaultdict(lambda: [0, 0])
    for sp in splits:
        pairs = [json.loads(l) for l in open(DATA / f"sort_{sp}" / "index.jsonl")]
        for run in runs or ("sort_m4_s0",):
            d = load(R / run / f"eval_{sp}_rows.json")
            if d is None:
                print(f"% {run}: no rows for {sp}"); continue
            by = defaultdict(list)
            for r in d["rows"]: by[r["pair"]].append(r)
            for pid, rs in by.items():
                pr = pairs[pid]; ex = pr["execution"]; ob = ex["objects"]; order = ex["order"]; dob = pr["demo"]["objects"]
                D, k = len(pr["demo"]["order"]), len(order); rs = sorted(rs, key=lambda r: r["j"])
                assert [r["j"] for r in rs] == list(range(k + 1)) and rs[-1]["stop"] and not any(r["stop"] for r in rs[:-1])
                moved = [typ(dob[n]) for n in pr["demo"]["order"]]
                half = sum(any((t[0] == m[0]) != (t[1] == m[1]) for m in moved) for t in (typ(o) for o in ob.values() if o["outcome"] == "leave"))
                g = int(np.sign(D - k))
                c = go[(g, min(half, 2))]; c[0] += 1; c[1] += not rs[-1]["stop_pred"]
                c = share[g]; c[0] += 1; c[1] += half > 0
                if k:
                    second = typ(ob[order[-1]]) in [typ(ob[n]) for n in order[:-1]]
                    c = early[(D, k - 1, second)]; c[0] += 1; c[1] += bool(rs[k - 1]["stop_pred"])
    cell = lambda c: "--" if c[0] == 0 else f"{f(c[1] / c[0])} ({c[1]}/{c[0]})"
    name = {-1: "Fewer steps than objects to sort", 0: "As many", 1: "More steps than objects to sort"}
    print(f"% runs {' '.join(runs)} on {'+'.join(splits)}. (a) final frames: the model goes on; columns: 0, 1, 2 or more objects that stay and half-match a moved demonstration object")
    for g in (-1, 0, 1):
        print(f"{name[g]} & " + " & ".join(cell(go[(g, n)]) for n in (0, 1, 2)) + f" \\\\   % scenes with a half match: {share[g][1]}/{share[g][0]}")
    tot = [np.sum([go[(g, n)] for g in (-1, 0, 1)], 0) for n in (0, 1, 2)]
    print("All & " + " & ".join(cell(t) for t in tot) + " \\\\")
    print("% (b) frames with one object left: the model stops; (demo steps, sorted): the remaining object is the first of its type | an object of its type is already in a bin")
    both = [0, 0, 0, 0]
    for D, j in sorted({(D, j) for D, j, _ in early}):
        a, b = early[(D, j, False)], early[(D, j, True)]
        print(f"%   ({D}, {j}): {cell(a)} | {cell(b)}")
        if a[0] and b[0]: both = [both[0] + a[0], both[1] + a[1], both[2] + b[0], both[3] + b[1]]
    print(f"% cells with both kinds: first of its type {cell(both[:2])}, second of its type {cell(both[2:])}")


HELD_OUT_SORT = {("red", "short", "A"), ("blue", "tall", "B"), ("green", "tall", "A"), ("yellow", "short", "B")}   # = icl.sort_data.HELD_OUT_SORT


def cmh(strata):
    """Cochran-Mantel-Haenszel test over 2x2 tables (a, b, c, d) = (seen right, seen wrong, held-out right, held-out
    wrong): the common odds ratio of an episode being right with a seen rule against a held-out rule, and the
    two-sided p-value of the chi-square statistic with continuity correction (one degree of freedom)."""
    from math import erfc, sqrt
    num = den = dev = var = 0.0
    for a_, b_, c_, d_ in strata:
        n = a_ + b_ + c_ + d_
        if n < 2 or min(a_ + b_, c_ + d_) == 0:
            continue
        num += a_ * d_ / n; den += b_ * c_ / n
        dev += a_ - (a_ + b_) * (a_ + c_) / n
        var += (a_ + b_) * (c_ + d_) * (a_ + c_) * (b_ + d_) / (n * n * (n - 1))
    chi = max(abs(dev) - 0.5, 0.0) ** 2 / var if var else 0.0
    return (num / den if den else float("inf")), erfc(sqrt(chi / 2))


def sortheld(splits="test,test2", *runs):
    """Episodes right with seen and with held-out rules (rows of icl.eval_sort_ckpt, recorded frames, own
    demonstration), per split and pooled over the comma-separated splits. A rule is held out when it has an
    assignment (colour, size, bin) that no training rule has; the demonstration then always shows that assignment,
    and the execution scene may or may not contain an object it applies to (reported separately). A rule that sorts
    more types is more likely to hold such an assignment, so held-out rules sort more types than seen ones; the
    pooled rates are therefore also given by the number of types the rule sorts, with the Cochran-Mantel-Haenszel
    test of seen against held-out rules at an equal number of sorted types, and the share that the seen rules would
    reach with the held-out rules' mix of sorted types (direct standardisation)."""
    from collections import Counter
    splits = splits.split(",")
    info = {}
    for sp in splits:
        for i, l in enumerate(open(DATA / f"sort_{sp}" / "index.jsonl")):
            pr = json.loads(l); ex = pr["execution"]["objects"].values()
            info[(sp, i)] = dict(held=any(tuple(r) in HELD_OUT_SORT for r in pr["rule"]), k=len(pr["execution"]["order"]),
                                 types=sum(o != "leave" for _, _, o in pr["rule"]),
                                 nobj=sum((o["colour"], o["kind"], o["outcome"]) in HELD_OUT_SORT for o in ex),
                                 last_held=[(lambda o: (o["colour"], o["kind"], o["outcome"]) in HELD_OUT_SORT)(pr["execution"]["objects"][n]) for n in pr["execution"]["order"]])
    comp = lambda held: ", ".join(f"{t}: {sum(1 for v in info.values() if v['held'] == held and v['types'] == t)}" for t in sorted({v["types"] for v in info.values()}))
    print(f"% pairs by the number of types the rule sorts ({'+'.join(splits)}): seen rules {comp(False)} | held-out rules {comp(True)}")
    pooled = {}
    for run in runs or ("sort_m4_s0",):
        res, one = {}, {}
        for sp in splits:
            d = load(R / run / f"eval_{sp}_rows.json")
            if d is None:
                print(f"% {run}: no rows for {sp}"); continue
            by = {}
            for r in d["rows"]:
                by.setdefault(r["pair"], []).append(r)
            res.update({(sp, pid): first_error(rs) for pid, rs in by.items()})
            assert all(rs[0]["held_out"] == info[(sp, pid)]["held"] for pid, rs in by.items()), "held-out flags disagree with the evaluation"
            for pid, rs in by.items():          # the frame with exactly one object left to sort: only that object is a valid pick
                v = info[(sp, pid)]
                r = next(r for r in rs if r["j"] == v["k"] - 1)
                key = "seen rule" if not v["held"] else ("object with the held-out assignment" if v["last_held"][-1] else "other object of a held-out rule")
                c = one.setdefault(key, [0, 0, 0]); c[0] += 1; c[1] += bool(r["stop_pred"]); c[2] += (not r["stop_pred"]) and not r["pick_valid"]
        ok = lambda ids: sum(res[i] == "right" for i in ids)
        frac = lambda ids: f"{ok(ids)}/{len(ids)}" + (f" ({ok(ids) / len(ids):.2f})" if ids else "")
        def line(label, ids):
            held = [i for i in ids if info[i]["held"]]; seen = [i for i in ids if not info[i]["held"]]
            w = [i for i in held if info[i]["nobj"]]; wo = [i for i in held if not info[i]["nobj"]]
            err = Counter(res[i] for i in held if res[i] != "right"); lo, hi = wilson(ok(held), len(held))
            print(f"% {run} {label}: all {frac(ids)}, seen rules {frac(seen)}, held-out rules {frac(held)} [Wilson {lo:.2f}-{hi:.2f}]"
                  f"; held-out with an object of the held-out assignment in the execution scene {frac(w)}, without {frac(wo)}; first errors of held-out episodes {dict(err)}")
            return held, seen
        for sp in splits:
            ids = [i for i in res if i[0] == sp]
            if ids: line(sp, ids)
        if len({i[0] for i in res}) > 1:
            held, seen = line("pooled", list(res))
            ts = sorted({info[i]["types"] for i in res})
            cell = lambda ids, t: [i for i in ids if info[i]["types"] == t]
            strata = [(ok(cell(seen, t)), len(cell(seen, t)) - ok(cell(seen, t)), ok(cell(held, t)), len(cell(held, t)) - ok(cell(held, t))) for t in ts]
            odds, pv = cmh(strata)
            a_, b_, c_, d_ = ok(seen), len(seen) - ok(seen), ok(held), len(held) - ok(held)
            crude, pc = cmh([(a_, b_, c_, d_)])
            std = sum(len(cell(held, t)) * ok(cell(seen, t)) / len(cell(seen, t)) for t in ts if cell(seen, t)) / len(held)
            print(f"%   pooled by types the rule sorts: seen " + ", ".join(f"{t}: {frac(cell(seen, t))}" for t in ts) + " | held-out " + ", ".join(f"{t}: {frac(cell(held, t))}" for t in ts))
            print(f"%   seen against held-out: crude odds ratio {crude:.2f} (p={pc:.3f}); at an equal number of sorted types (Mantel-Haenszel) {odds:.2f} (p={pv:.3f}); "
                  f"seen rules with the held-out mix of sorted types would give {std:.2f}, held-out rules give {ok(held) / len(held):.2f}")
            print("%   frames with one object left to sort, by that object: " + "; ".join(f"{k}: {c[0]} frames, early stop {c[1]}, wrong object {c[2]} ({(c[1] + c[2]) / c[0]:.2f} wrong)" for k, c in sorted(one.items())))
            for t in ts:
                for key, ids in (("seen", cell(seen, t)), ("held", cell(held, t))):
                    c = pooled.setdefault((t, key), [0, 0]); c[0] += ok(ids); c[1] += len(ids)
            for k, c in one.items():
                q = pooled.setdefault(("one", k), [0, 0, 0]); q[0] += c[0]; q[1] += c[1]; q[2] += c[2]
    if len(runs) > 1 and pooled:
        ts = sorted({t for t, _ in pooled if t != "one"})
        print(f"% all {len(runs)} runs together, frames with one object left to sort: " + "; ".join(f"{k[1]}: {c[0]} frames, {(c[1] + c[2]) / c[0]:.3f} wrong" for k, c in sorted(pooled.items(), key=str) if k[0] == "one"))
        print(f"% all {len(runs)} runs together, by types the rule sorts: " + " | ".join(f"{t}: seen {pooled[(t, 'seen')][0]}/{pooled[(t, 'seen')][1]} ({pooled[(t, 'seen')][0] / max(pooled[(t, 'seen')][1], 1):.2f}), "
              f"held-out {pooled[(t, 'held')][0]}/{pooled[(t, 'held')][1]} ({pooled[(t, 'held')][0] / max(pooled[(t, 'held')][1], 1):.2f})" for t in ts))


def physdemo(run="gate_m1_ptr_s0", fn="eval_physdemo_seed500.json"):
    """Meaning-preserving control of the relational task (scripts/eval_policy.py --modes informative,physics_demo):
    every task once with the rendered demonstration (start and end frame of a teleported object) and once with a
    demonstration that the scripted expert executes under physics before its end frame is rendered."""
    d = load(R / run / fn)
    if d is None:
        print(f"% {run}: no {fn}"); return
    a, b = d["episodes"]["informative"], d["episodes"]["physics_demo"]
    assert [e["ep"] for e in a] == [e["ep"] for e in b]
    sa = [e["verdict"]["success"] for e in a]; sb = [e["verdict"]["success"] for e in b]
    dv = [e["demo_verdict"]["success"] for e in b]
    only_a = sum(x and not y for x, y in zip(sa, sb)); only_b = sum(y and not x for x, y in zip(sa, sb))
    for name, eps, ok in (("Rendered demonstration", a, sa), ("Demonstration executed under physics", b, sb)):
        lo, hi = wilson(sum(ok), len(ok))
        print(f"{name} & {len(ok)} & {f(sum(ok) / len(ok))} ({f(lo)}--{f(hi)}) & {f(float(np.mean([e['pick_correct'] for e in eps])))} & {float(np.median([e['goal_err_cm'] for e in eps])):.1f} \\\\")
    from collections import Counter
    print(f"% {run}: rendered {sum(sa)}/{len(sa)}, executed {sum(sb)}/{len(sb)}; only rendered {only_a}, only executed {only_b}, exact McNemar p = {mcnemar(only_a, only_b):.3f}")
    print(f"%   the expert's own demonstration succeeds in {sum(dv)}/{len(dv)} (reasons of the others: {dict(Counter(e['demo_verdict']['reason'] for e in b if not e['demo_verdict']['success']))}); "
          f"execution after a failed demonstration succeeds in {sum(y for y, v in zip(sb, dv) if not v)}/{sum(not v for v in dv)}, after a successful one in {sum(y for y, v in zip(sb, dv) if v)}/{sum(dv)}")
    print(f"%   failure reasons: rendered {dict(Counter(e['verdict']['reason'] for e in a if not e['verdict']['success']))}, executed {dict(Counter(e['verdict']['reason'] for e in b if not e['verdict']['success']))}")


def sortsize(*runs):
    """Training-set size for the last sorting model: episodes right on the validation and test splits for runs trained
    on the first N training pairs with seen rules (--max-pairs of sort_train, which has 1082, or all 2146 of
    sort_train3k), with the number of step samples."""
    runs = runs or ("sort_m4_n270", "sort_m4_n541", "sort_m4_s0", "sort_m4_3k_s0")
    runs = [r for r in runs if load(R / r / "eval_test.json") is not None]
    splits = [sp for sp in ("val", "test", "test2", "test3", "held") if all(load(R / r / f"eval_{sp}.json") is not None for r in runs)]
    for r in runs:
        cfg = load(R / r / "config.json")
        seen = sum(not any(tuple(t) in HELD_OUT_SORT for t in json.loads(l)["rule"]) for l in open(DATA / Path(cfg["train_dir"]).name / "index.jsonl"))
        cells = []
        for sp in splits:
            e = load(R / r / f"eval_{sp}.json")
            cells += [f(e["informative"]["all"]["episode_ok_set"])]
        e = load(R / r / "eval_test.json")
        k3 = [round(load(R / r / f"eval_{sp}.json")["informative"]["all"]["episode_ok_set"] * 150) for sp in ("test", "test2", "test3") if sp in splits]
        print(f"{min(seen, cfg.get('max_pairs') or seen)} & {cfg['n_train_steps']} & " + " & ".join(cells) + (f" & {f(sum(k3) / 450)}" if len(k3) == 3 else "")
              + f" & {f(e['informative']['all']['pick_valid'])} \\\\   % {r}, best step {e['step']}, splits {splits}, the three test splits together, then valid next on test"
              + (f"; three test splits {sum(k3)}/450" if len(k3) == 3 else ""))


def sorttypematch(split="test,test2,test3,held", *runs):
    """Does the match tell the object types apart (icl.eval_type_match -> runs/<run>/typematch_<split>.json)? One row
    per run over the given splits: execution objects, the share whose best-scoring demonstration object has their
    colour and size (all, and those with a demonstration object that shares only the colour or only the size), and the
    probability that a same-type pair scores above a pair that shares the colour only, the size only, orange beside
    yellow at equal size, nothing."""
    from math import comb
    splits = split.split(","); kinds = ("colour_only", "size_only", "orange_yellow", "none"); wrong = {}
    def auc(pos, neg):
        pos, neg = np.asarray(pos, float), np.asarray(neg, float)
        allv = np.concatenate([pos, neg]); _, inv, cnt = np.unique(allv, return_inverse=True, return_counts=True)
        rank = (np.cumsum(cnt) - (cnt - 1) / 2)[inv]
        return float((rank[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))
    for r in runs:
        d = [load(R / r / f"typematch_{sp}.json") for sp in splits]
        if any(x is None for x in d):
            print(f"% {r}: typematch files missing for {[sp for sp, x in zip(splits, d) if x is None]}"); continue
        t = {k: (sum(x["top1"][k]["right"] for x in d), sum(x["top1"][k]["n"] for x in d)) for k in ("all", "with_half_match", "without_half_match")}
        sc = {k: sum((x["scores"][k] for x in d), []) for k in ("same",) + kinds}
        a = [auc(sc["same"], sc[k]) for k in kinds]
        lo, hi = wilson(*t["all"])
        print(f"{r} & {t['all'][1]} & {f(t['all'][0] / t['all'][1], 3)} & {f(t['with_half_match'][0] / t['with_half_match'][1], 3)} & " + " & ".join(f(x, 3) for x in a) + " \\\\"
              f"   % best-scoring demo object of the object's type {t['all'][0]}/{t['all'][1]} (Wilson {lo:.3f}-{hi:.3f}), with a half match in the demo "
              f"{t['with_half_match'][0]}/{t['with_half_match'][1]}, without {t['without_half_match'][0]}/{t['without_half_match'][1]}; pairs: same {len(sc['same'])}, "
              + ", ".join(f"{k} {len(sc[k])}" for k in kinds) + f"; trained with --type-match: {d[0]['trained_with_type_match']}")


def sortabstain(*runs, splits=("test", "test2", "test3", "held")):
    """The switch that makes a model stop on a demonstration without a step (SortICLModel.abstain_no_step;
    icl.eval_sort_ckpt --abstain-no-step --name <split>_abstain): episodes right with a demonstration without and with
    the switch (and how many episodes change), episodes right without a demonstration without and with it, and the
    share of the frames without a demonstration in which the model with the switch stops."""
    for r in runs:
        t = np.zeros(7, int); stops = []
        for sp in splits:
            a, b = _sort_eps(r, sp), _sort_eps(r, f"{sp}_abstain")
            ja, jb = load(R / r / f"eval_{sp}.json"), load(R / r / f"eval_{sp}_abstain.json")
            if a is None or b is None or jb is None:
                print(f"% {r} {sp}: evaluation missing"); break
            assert jb["abstain_no_step"] is True and set(a) == set(b)
            rows = load(R / r / f"eval_{sp}_abstain_rows.json")
            nd = lambda j: round(j["no_demo"]["all"]["episode_ok_set"] * j["no_demo"]["all"]["n_pairs"])
            t += np.array([len(a), sum(v[0] for v in a.values()), sum(v[0] for v in b.values()), sum(a[k][0] != b[k][0] for k in a), nd(ja), nd(jb), 0])
            stops.append((jb["no_demo"]["all"]["stop_acc"], jb["no_demo"]["all"]["n_steps"], jb["informative"]["all"]["n_steps"]))
        else:
            print(f"% {r}: with a demonstration {t[1]}/{t[0]} episodes right, with the switch {t[2]}/{t[0]} ({t[3]} episodes change); "
                  f"without a demonstration {t[4]}/{t[0]} right, with the switch {t[5]}/{t[0]}; frames without a demonstration: " +
                  ", ".join(f"{sp} stop accuracy {x[0]:.3f} of {x[1]}" for sp, x in zip(splits, stops)))


def sortallfail(*runs, splits=("test", "test2", "test3", "held")):
    """Episodes that every one of several runs fails (rows of icl.eval_sort_ckpt, decision dumps of
    icl.dump_sort_pointers). The episodes by the number of runs that fail them; for those that all runs fail: in how
    many every run goes on after the last object and whether all pick the same object, what the type of the picked
    object shares with the moved types (classes of sorthalfpick), and which of its two matches is higher at its
    centre patch: A the match with the moved objects; B the match with the left objects while its pick logit is
    above zero; C the match with the left objects and its pick logit at or below zero. Last, for every run, the same
    three classes over all final frames in which it goes on and picks an object left on the table."""
    from collections import Counter
    typ = lambda o: (o["colour"], o["kind"])
    def share(t, moved):
        hm = [m for m in moved if (t[0] == m[0]) != (t[1] == m[1])]
        return "nothing" if not hm else ("the colour only" if all(m[0] == t[0] for m in hm) else "the size only" if all(m[1] == t[1] for m in hm) else "colour and size with two objects")
    def klass(fr, n):
        ob = fr["objects"][n]
        return "A" if ob["move_match"] > ob["stay_match"] else "B" if ob["pick_logit"] > 0 else "C"
    E = {r: {(sp, i): bool(v[0]) for sp in splits for i, v in _sort_eps(r, sp).items()} for r in runs}
    keys = list(E[runs[0]]); nf = Counter(sum(not E[r][k] for r in runs) for k in keys)
    allfail = [k for k in keys if all(not E[r][k] for r in runs)]
    print(f"% {len(keys)} episodes of {'+'.join(splits)} by the number of the {len(runs)} runs ({', '.join(runs)}) that fail them: " + ", ".join(f"{a}: {b}" for a, b in sorted(nf.items())))
    idx = {sp: [json.loads(l) for l in open(DATA / f"sort_{sp}" / "index.jsonl")] for sp in splits}
    P = {r: {sp: load(R / r / f"pointers_{sp}.json") for sp in splits} for r in runs}
    if any(P[r][sp] is None for r in runs for sp in splits):
        print("% decision dumps missing for some run or split"); return
    go_all = same = 0; kinds = Counter(); oy = 0; cls = Counter(); steps = Counter(); left_type = 0
    for sp, i in allfail:
        pr = idx[sp][int(i)]; ob = pr["execution"]["objects"]; dm = pr["demo"]["objects"]
        moved = [typ(dm[n]) for n in pr["demo"]["order"]]; leftd = {typ(o) for n, o in dm.items() if n not in pr["demo"]["order"]}
        frs = [P[r][sp]["pairs"][str(i)]["frames"][-1] for r in runs]
        going = [fr for fr in frs if not fr["stop"] and fr.get("pick_obj") in fr["objects"]]
        nd, ns = len(pr["demo"]["order"]), len(pr["execution"]["order"])
        for fr in going:
            cls[klass(fr, fr["pick_obj"])] += 1; steps["more" if nd > ns else "fewer" if nd < ns else "as many"] += 1
        if len(going) == len(runs):
            go_all += 1; picks = {fr["pick_obj"] for fr in going}; same += len(picks) == 1
            if len(picks) == 1:
                t = typ(ob[going[0]["pick_obj"]]); k = share(t, moved); kinds[k] += 1; left_type += t in leftd
                oy += k == "the size only" and any(m[1] == t[1] and {m[0], t[0]} == {"orange", "yellow"} for m in moved)
    print(f"% failed by all: {len(allfail)}; every run goes on after the last object in {go_all} of them and all pick the same object in {same}; that object shares with the moved types: "
          + ", ".join(f"{k} {v}" for k, v in kinds.most_common()) + f" (orange beside yellow at equal size {oy}); its type is among the objects the demonstration left in {left_type}")
    print(f"% the {sum(cls.values())} final frames of these episodes in which a run goes on: A (matches a moved object better) {cls['A']}, B (matches a left object better, pick logit above zero) {cls['B']}, "
          f"C (matches a left object better, pick logit at or below zero) {cls['C']}; demonstration with more / as many / fewer steps than objects to sort: {steps['more']} / {steps['as many']} / {steps['fewer']}")
    for r in runs:
        t = Counter(); n = 0
        for sp in splits:
            for i, rec in P[r][sp]["pairs"].items():
                fr = rec["frames"][-1]
                if fr["stop"] or fr.get("pick_obj") not in fr["objects"]: continue
                n += 1; t[klass(fr, fr["pick_obj"])] += 1
        print(f"% {r}: goes on and picks an object left on the table in {n} of {sum(len(P[r][sp]['pairs']) for sp in splits)} final frames: A {t['A']}, B {t['B']}, C {t['C']}")


def _diff_rule(run, sp, tau):
    """pair -> (every frame right, an early stop, no stop after the last object, a pick of an object that stays) for the
    rule 'pick the object with the largest (match with the moved objects - match with the left objects) if above tau'."""
    d = load(R / run / f"pointers_{sp}.json")
    if d is None: return None
    out = {}
    for i, rec in d["pairs"].items():
        e = l = w = False
        for fr in rec["frames"]:
            obs = fr["objects"]
            if not obs: continue
            todo = any(o["outcome"] != "leave" for o in obs.values())
            sc = {m: o["move_match"] - o["stay_match"] for m, o in obs.items()}; best = max(sc, key=sc.get)
            if sc[best] > tau:
                if not todo: l = True
                elif obs[best]["outcome"] == "leave": w = True
            elif todo: e = True
        out[int(i)] = (not (e or l or w), e, l, w)
    return out


def sortdiffrule(*runs, splits=("test", "test2", "test3", "held"), val="val"):
    """A decision that reads only the two matches of a model with the stay pointer (decision dumps): in every
    recorded frame each object still on the table scores its match with the moved demonstration objects minus its
    match with the left ones, at its centre patch; the best object is picked if its score is above a threshold,
    otherwise the episode stops. The threshold is the one with the most validation episodes right (-3 to 3 in steps
    of 0.5; ties: the one nearest to 0). An episode is right if every frame is (a pick of an object the rule sorts, a
    stop when none is left); the bin is not judged, and the objects' patches come from the records. One row per
    run: the threshold, the episodes right on the ordinary splits and with held-out rules against the model's own,
    the exact McNemar test over all, and the episodes with an early stop, without the last stop, with a wrong pick."""
    taus = [x / 2 for x in range(-6, 7)]
    for run in runs:
        v = {t: _diff_rule(run, val, t) for t in taus}
        if v[0.0] is None: print(f"% {run}: no dump of {val}"); continue
        nv = {t: sum(x[0] for x in v[t].values()) for t in taus}; tau = max(taus, key=lambda t: (nv[t], -abs(t)))
        tot = np.zeros(9, int); per = {}
        for sp in splits:
            a, b = _diff_rule(run, sp, tau), _sort_eps(run, sp)
            if a is None or b is None: print(f"% {run}: {sp} missing"); continue
            for i in a:
                x, y = a[i], b[i]; key = "held" if sp == "held" else "ordinary"
                per.setdefault(key, [0, 0, 0]); per[key][0] += 1; per[key][1] += x[0]; per[key][2] += y[0]
                tot += np.array([1, x[0], y[0], x[0] and not y[0], y[0] and not x[0], x[1], x[2], x[3], 0])
        o, h = per.get("ordinary", [0, 0, 0]), per.get("held", [0, 0, 0])
        print(f"{run} & {tau:g} & {o[1]} & {o[2]} & {h[1]} & {h[2]} & {tot[1]} & {tot[2]} \\\\   % validation {nv[tau]}/{len(v[tau])} at the chosen threshold ("
              + ", ".join(f"{t:g}: {nv[t]}" for t in taus if abs(t) <= 2) + f"); ordinary {o[1]}/{o[0]} against the model's {o[2]}, held-out rules {h[1]}/{h[0]} against {h[2]}; "
              f"all {tot[1]}/{tot[0]} against {tot[2]}: only the rule {tot[3]}, only the model {tot[4]}, exact McNemar p = {mcnemar(int(tot[3]), int(tot[4])):.4f}; "
              f"the rule: early stop {tot[5]}, no last stop {tot[6]}, pick of an object that stays {tot[7]}")


def sortstaygain(*runs, splits=("test", "test2", "test3", "held"), val="val"):
    """The gate of the stay pointer multiplied by a gain at evaluation (<run>/staygain.json of icl.eval_stay_gain; 1 is
    the model as trained). The gain is the one with the most validation episodes right (ties: the one nearest to 1).
    One row per run: the gain, the episodes right on the ordinary splits and with held-out rules at gain 1 and at the
    chosen gain, the exact McNemar test over all, the episodes with an early stop and without the last stop at both."""
    for run in runs:
        d = load(R / run / "staygain.json")
        if d is None: print(f"% {run}: no staygain.json"); continue
        gains = [f"{g:g}" for g in d["gains"]]; S = d["splits"]
        nv = {g: sum(e[0] for e in S[val][g].values()) for g in gains}; g = max(gains, key=lambda x: (nv[x], -abs(float(x) - 1)))
        def tally(gg):
            t = {"ordinary": [0, 0], "held": [0, 0]}; e = l = 0
            for sp in splits:
                for i, x in S[sp][gg].items():
                    k = "held" if sp == "held" else "ordinary"; t[k][0] += 1; t[k][1] += x[0]; e += x[1]; l += x[2]
            return t, e, l
        t1, e1, l1 = tally("1"); tg, eg, lg = tally(g)
        b = sum(S[sp][g][i][0] and not S[sp]["1"][i][0] for sp in splits for i in S[sp][g]); c = sum(S[sp]["1"][i][0] and not S[sp][g][i][0] for sp in splits for i in S[sp][g])
        n = t1["ordinary"][0] + t1["held"][0]
        print(f"{run} & {g} & {t1['ordinary'][1]} & {tg['ordinary'][1]} & {t1['held'][1]} & {tg['held'][1]} & {t1['ordinary'][1] + t1['held'][1]} & {tg['ordinary'][1] + tg['held'][1]} \\\\   % validation by gain: "
              + ", ".join(f"{x}: {nv[x]}/{len(S[val][x])}" for x in gains) + f"; evaluation splits by gain (ordinary + held-out rules): "
              + ", ".join(f"{x}: {tally(x)[0]['ordinary'][1]} + {tally(x)[0]['held'][1]}" for x in gains)
              + f"; gain {g} against 1 over the {n} episodes: gained {b}, lost {c}, exact McNemar p = {mcnemar(int(b), int(c)):.4f}; early stops {e1} -> {eg}, missing stops {l1} -> {lg}")
    # one gain for all runs given: the most validation episodes right summed over the runs (ties: the one nearest to 1)
    D = [(run, load(R / run / "staygain.json")) for run in runs]; D = [(run, d) for run, d in D if d is not None]
    if len(D) > 1:
        gains = [f"{g:g}" for g in D[0][1]["gains"]]
        nv = {g: sum(sum(e[0] for e in d["splits"][val][g].values()) for _, d in D) for g in gains}; nval = sum(len(d["splits"][val]["1"]) for _, d in D)
        g = max(gains, key=lambda x: (nv[x], -abs(float(x) - 1)))
        print(f"% one gain for the {len(D)} runs: validation episodes right by gain " + ", ".join(f"{x}: {nv[x]}" for x in gains) + f" of {nval}; chosen {g}")
        for run, d in D:
            S = d["splits"]; a = [S[sp]["1"][i][0] for sp in splits for i in S[sp]["1"]]; b_ = [S[sp][g][i][0] for sp in splits for i in S[sp]["1"]]
            ga, lo = sum(y and not x for x, y in zip(a, b_)), sum(x and not y for x, y in zip(a, b_))
            held = (sum(S["held"]["1"][i][0] for i in S["held"]["1"]), sum(S["held"][g][i][0] for i in S["held"]["1"])) if "held" in splits else (0, 0)
            print(f"%   {run}: {sum(a)} -> {sum(b_)} of {len(a)} (held-out rules {held[0]} -> {held[1]}); gained {ga}, lost {lo}, exact McNemar p = {mcnemar(int(ga), int(lo)):.4f}; "
                  f"early stops {sum(S[sp]['1'][i][1] for sp in splits for i in S[sp]['1'])} -> {sum(S[sp][g][i][1] for sp in splits for i in S[sp][g])}, "
                  f"missing stops {sum(S[sp]['1'][i][2] for sp in splits for i in S[sp]['1'])} -> {sum(S[sp][g][i][2] for sp in splits for i in S[sp][g])}")


def sortcontrolmoves(*runs):
    """What the robot moves in the closed-loop controls (scripts/eval_sort.py), without and with the rule for a
    demonstration without a step (--abstain-no-step; isaac_abstain.sh; isaac_nodemo.sh): per run, result file and control, the
    episodes completed, the scenes in which nothing is moved and in which every object is moved, the objects moved
    of all objects, the objects that the rule sorts by where they end, and the objects that should stay but are
    moved. The scenes of two result files are the same only if the files ran the same list of modes: the generator
    draws once more per episode for the demonstration of another rule."""
    files = (("eval_sort_controls_seed200.json", "no rule"), ("eval_sort_controls_abstain_seed200.json", "with the rule"),
             ("eval_sort_nodemo_abstain_seed200.json", "with the rule, earlier run"),
             ("eval_sort_nodemo_seed200.json", "no rule, the control without a demonstration alone (isaac_nodemo.sh)"))
    for run in runs:
        for fn, label in files:
            d = load(R / run / fn)
            if d is None: continue
            for mode, es in d["episodes"].items():
                if not es: continue
                mv = [len(set(e["moved"])) for e in es]; v = [e["verdict"] for e in es]
                nobj, nsort = sum(e["n_objects"] for e in es), sum(e["n_sortable"] for e in es)
                print(f"% {run} {fn} ({label}; abstain_no_step {d.get('abstain_no_step', False)}) {mode}: {sum(x['success'] for x in v)}/{len(es)} completed; "
                      f"nothing moved in {sum(m == 0 for m in mv)} scenes, every object moved in {sum(m == e['n_objects'] for m, e in zip(mv, es))}; "
                      f"objects moved {sum(mv)}/{nobj}; of the {nsort} objects that the rule sorts: right bin {sum(x['sorted'] for x in v)}, other bin {sum(x['wrong_bin'] for x in v)}, "
                      f"not sorted {sum(x['missed'] for x in v)}; of the {nobj - nsort} that should stay: moved {sum(x['moved_leave'] for x in v)}; toppled {sum(x['toppled'] for x in v)}")


def sortsummary(*specs, splits=("test", "test2", "test3", "held")):
    """One row per sorting model for the overview table: episodes right offline on the three ordinary splits and on
    the split with held-out rules, episodes completed in closed loop, pairs with both executions right in the rule
    switch, and the objects that the robot moves in the closed-loop control without a demonstration. A spec is
    label=offline run[:closed-loop run[:switch run[:controls run]]]; a later run defaults to the one before it, and -
    marks a stage that was not run (default: the first seeds on the 1082 pairs)."""
    specs = specs or ("Plain model=sort_m0_s0:-:-:-", "+ P + G=sort_m1_s0", "+ P + G + D + R=sort_m2_s0", "+ P + G + D + R + S + N=sort_m4_s0",
                      "+ K=sort_m7_s0:sort_m7_s0:-:-", "+ K + T=sort_m8_s0", "+ K + T + A=sort_m10_s0")
    for spec in specs:
        label, runs = spec.split("="); runs = runs.split(":")
        while len(runs) < 4: runs.append(runs[-1])
        off, closed, switch, ctrl = runs
        eps = [_sort_eps(off, sp) for sp in splits]
        if any(e is None for e in eps): print(f"% {label}: offline evaluation of {off} missing"); continue
        ok = [sum(v[0] for v in e.values()) for e in eps]; n = [len(e) for e in eps]
        cells = [f(sum(ok[:3]) / sum(n[:3])), f(ok[3] / n[3])]; notes = [f"{off}: ordinary {sum(ok[:3])}/{sum(n[:3])}, held-out rules {ok[3]}/{n[3]}"]
        d = load(R / closed / "eval_sort_main_seed100.json") if closed != "-" else None
        if d: e = d["episodes"]["informative"]; k = sum(x["verdict"]["success"] for x in e); cells.append(f"{k}"); notes.append(f"{closed}: closed loop {k}/{len(e)}")
        else: cells.append("--")
        d = load(R / switch / "eval_sort_switch_seed400.json") if switch != "-" else None
        if d: e = d["episodes"]["switch"]; k = sum(x["verdict"]["success"] for x in e); cells.append(f"{k}"); notes.append(f"{switch}: switch {k}/{len(e)}")
        else: cells.append("--")
        d = load(R / ctrl / "eval_sort_controls_seed200.json") if ctrl != "-" else None
        star = ""
        if d is None and ctrl != "-":   # the control without a demonstration alone (isaac_nodemo.sh): other scenes after the first
            d = load(R / ctrl / "eval_sort_nodemo_seed200.json"); star = "$^{*}$"
        if d and d["episodes"].get("no_demo"):
            e = d["episodes"]["no_demo"]; mv = sum(len(set(x["moved"])) for x in e); nobj = sum(x["n_objects"] for x in e)
            cells.append(f"{mv}{star}"); notes.append(f"{ctrl}: without a demonstration {mv}/{nobj} objects moved, {sum(x['verdict']['success'] for x in e)}/{len(e)} completed, nothing moved in {sum(not x['moved'] for x in e)} scenes")
        else: cells.append("--")
        print(f"{label} & " + " & ".join(cells) + " \\\\   % " + "; ".join(notes))


def sortrender(fn="render_noise_probe_seed100_p6_jpeg.json", first=None):
    """Test-retest of the sorting decisions when one pair is rendered several times (scripts/render_noise_probe.py).
    Per model: pairs right in each pass, in every pass, in none; the share of pairs in which two renders give another
    outcome; the errors by kind and whether they appear in every pass of the pair; the spread of the stop logit
    between passes. With decisions on the mean of several renders: the same for those. With the JPEG round trip of
    the datasets: the same renders decided on raw and on compressed frames. Between models: how often two models
    differ on one render. For the first 50 pairs, which are those of the closed-loop runs: the closed-loop outcome
    by how many passes of the pair are right. Intervals: percentile bootstrap over the pairs (2000 draws).
    first: use only the first so many pairs."""
    from collections import Counter
    from itertools import combinations
    d = load(R / fn); E = d["episodes"][: int(first)] if first else d["episodes"]; P = d["passes"]; K = d.get("mean", 0); J = d.get("jpeg", 0)
    models = list(E[0]["episode_right"]); n = len(E); pp = list(combinations(range(P), 2))
    boot = np.random.default_rng(0).integers(0, n, size=(2000, n))
    def ci(per_ep, nd=2):
        m = np.asarray(per_ep, float)[boot].mean(1); return f"{np.percentile(m, 2.5):.{nd}f}--{np.percentile(m, 97.5):.{nd}f}"
    def sd(a):
        a = np.array(a); return np.sqrt(((a - a.mean(1, keepdims=True)) ** 2).sum() / (a.shape[0] * (P - 1)))
    def flips(a):
        a = np.array(a); return int(((a > 0).any(1) & (a <= 0).any(1)).sum())
    def mean_lines(get, acc, dis, m):
        keys = list(get(E[0])[m]); mr = np.array([[get(e)[m][k] for k in keys] for e in E], bool)
        sets = [set(k.split("-")) for k in keys]; dj = [(i, j) for i in range(len(keys)) for j in range(i + 1, len(keys)) if not sets[i] & sets[j]]
        mdis = np.mean([mr[:, i] != mr[:, j] for i, j in dj], axis=0); macc = mr.mean(1)
        return (f"on the mean of the tokens of {K} renders ({len(keys)} choices, {len(dj)} disjoint splits): right {macc.mean():.3f} ({ci(macc)}), gain over one render {(macc - acc).mean():+.3f} ({ci(macc - acc, 3)}); "
                f"two disjoint sets give another outcome in {mdis.mean():.3f} ({ci(mdis)}), change {(mdis - dis).mean():+.3f} ({ci(mdis - dis, 3)})")
    def detail(e_get, m):
        """Errors by kind and stop-logit spread for one variant; e_get(e) -> (frame_right, decisions) of the pair."""
        kinds, some, every = Counter(), Counter(), Counter(); lg = {"first": [], "middle": [], "last": []}
        for e in E:
            fr_, dec = e_get(e); Ks, per = e["n_sortable"], []
            for k in range(P):
                errs = set()
                for j, ok in enumerate(fr_[m][k]):
                    if not ok:
                        stop = dec[k][j][m]["stop_logit"] > 0
                        errs.add("no last stop" if j == Ks else ("stop in the first frame" if j == 0 else "early stop later") if stop else "wrong pick")
                per.append(errs); kinds.update(errs)
            for kind in set().union(*per):
                (every if all(kind in q for q in per) else some)[kind] += 1
            for j in range(Ks + 1):
                lg["first" if j == 0 else "last" if j == Ks else "middle"].append([dec[k][j][m]["stop_logit"] for k in range(P)])
        print(f"%     errors over the {n * P} renderings of a pair: " + (", ".join(f"{k} {v}" for k, v in kinds.most_common()) or "none") + "; pairs with the error in some passes only: "
              + (", ".join(f"{k} {v}" for k, v in some.most_common()) or "none") + "; in every pass: " + (", ".join(f"{k} {v}" for k, v in every.most_common()) or "none"))
        print("%     stop logit, SD between passes of one frame: " + ", ".join(f"{k} frames {sd(v):.2f} (n {len(v)}, sign differs in {flips(v)})" for k, v in lg.items() if v))
        allf = np.array([v for part in lg.values() for v in part]); return (allf - allf.mean(1, keepdims=True)).ravel()
    fr = [x for e in E for k in range(1, P) for part in ("demo", "execution") for x in e["differences"][f"pass0_pass{k}"][part]]
    print(f"% {fn}: {n} pairs, {P} passes, {len(fr)} frame comparisons with the first pass: overhead token cosine {np.mean([x['token_cos']['overhead'] for x in fr]):.3f} "
          f"(5th percentile {np.percentile([x['token_cos']['overhead'] for x in fr], 5):.3f}), wrists {np.mean([x['token_cos'][c] for x in fr for c in x['token_cos'] if c != 'overhead']):.3f}; "
          f"pixels differ by {np.mean([x['pixel_mean_abs'] for x in fr]):.2f} grey levels on average, {100 * np.mean([x['pixel_share_over_24'] for x in fr]):.2f}% by more than 24; "
          f"largest object shift {max(x['object_shift_mm'] for x in fr):.2f} mm")
    if J:
        print(f"% JPEG quality {J}: overhead token cosine of a frame with its compressed version {np.mean([e['jpeg']['token_cos_with_raw']['overhead'] for e in E]):.3f}, "
              f"wrists {np.mean([e['jpeg']['token_cos_with_raw'][c] for e in E for c in e['jpeg']['token_cos_with_raw'] if c != 'overhead']):.3f}; "
              f"between two renders, both compressed: overhead {np.mean([e['jpeg']['token_cos_between_passes']['overhead'] for e in E]):.3f}")
    right, dev = {}, {}
    for m in models:
        r = np.array([e["episode_right"][m] for e in E], bool); right[m] = r
        dis = np.mean([r[:, a] != r[:, b] for a, b in pp], axis=0); acc = r.mean(1)
        print(f"% {m}: right per pass {r.sum(0).tolist()} of {n} (mean {acc.mean():.3f}, {ci(acc)}); right in every pass {int(r.all(1).sum())}, in none {int((~r).all(1).sum())}, "
              f"in some {int((r.any(1) & ~r.all(1)).sum())}; two renders give another outcome in {dis.mean():.3f} of the pairs ({ci(dis)})")
        if K:
            print("%   " + mean_lines(lambda e: e["mean_episode_right"], acc, dis, m))
        dev[m] = detail(lambda e: (e["frame_right"], e["decisions"]), m)
        if J:
            j = np.array([e["jpeg"]["episode_right"][m] for e in E], bool); jdis = np.mean([j[:, a] != j[:, b] for a, b in pp], axis=0); jacc = j.mean(1)
            better, worse = int((j.sum(1) > r.sum(1)).sum()), int((j.sum(1) < r.sum(1)).sum())
            print(f"%   after JPEG: right per pass {j.sum(0).tolist()} (mean {jacc.mean():.3f}, {ci(jacc)}), against raw {(jacc - acc).mean():+.3f} ({ci(jacc - acc, 3)}); renderings right only raw {int((r & ~j).sum())}, "
                  f"only after JPEG {int((j & ~r).sum())} of {n * P}; pairs with more passes right after JPEG {better}, with fewer {worse} (sign test p = {mcnemar(better, worse):.4f}); "
                  f"right in every pass {int(j.all(1).sum())}, in none {int((~j).all(1).sum())}, in some {int((j.any(1) & ~j.all(1)).sum())}; two renders give another outcome in {jdis.mean():.3f} ({ci(jdis)}), "
                  f"against raw {(jdis - dis).mean():+.3f} ({ci(jdis - dis, 3)}); one render raw and compressed gives another outcome in {np.mean(r != j):.3f}")
            if K:
                print("%   after JPEG, " + mean_lines(lambda e: e["jpeg"]["mean_episode_right"], jacc, jdis, m))
            detail(lambda e: (e["jpeg"]["frame_right"], e["jpeg"]["decisions"]), m)
    if len(models) > 1:
        dm = {(a, b): float(np.mean(right[a] != right[b])) for a, b in combinations(models, 2)}
        cm = {(a, b): float(np.corrcoef(dev[a], dev[b])[0, 1]) for a, b in combinations(models, 2)}
        print("% two models on one render give another outcome in: " + ", ".join(f"{a}/{b} {v:.3f}" for (a, b), v in dm.items()))
        print("% correlation between two models of the deviation of a frame's stop logit from its mean over the passes: " + ", ".join(f"{a}/{b} {v:.2f}" for (a, b), v in cm.items()))
    for m in models:
        c = load(R / m / "eval_sort_main_seed100.json")
        if not c or "informative" not in c["episodes"]:
            continue
        ce = c["episodes"]["informative"]; m50 = min(50, n, len(ce))
        assert all(E[i]["instruction"] == ce[i]["instruction"] for i in range(m50)), "not the pairs of the closed-loop run"
        by = {"every pass right": [], "some": [], "no pass right": []}
        for i in range(m50):
            r = E[i]["episode_right"][m]
            by["every pass right" if all(r) else "no pass right" if not any(r) else "some"].append(ce[i]["verdict"])
        print(f"% {m} in closed loop on the first {m50} pairs, by the passes of the pair: " + "; ".join(
            f"{k}: completed {sum(v['success'] for v in vs)}/{len(vs)}" + (f" (failures: {dict(Counter(v['reason'] for v in vs if not v['success']))})" if any(not v['success'] for v in vs) else "")
            for k, vs in by.items()))
    for i in (1, 20):
        if i < n:
            print(f"% pair {i}, stop logit of the first frame by pass: " + "; ".join(f"{m} " + " ".join(f"{E[i]['decisions'][k][0][m]['stop_logit']:+.1f}" for k in range(P)) for m in models))
    sub = [e["subframes"] for e in E if "subframes" in e]
    for s_ in (sorted(sub[0], key=int) if sub else []):
        a = [x[s_]["repeat"] for x in sub]; b = [x[s_]["against_reference"] for x in sub]; l = np.array([list(x[s_]["stop_logit"].values()) for x in sub])
        print(f"% renderer, {s_} subframes ({len(sub)} pairs): two renders in a row: token cosine {np.mean([x['token_cos']['overhead'] for x in a]):.3f}, pixels {np.mean([x['pixel_mean_abs'] for x in a]):.2f}; "
              f"against a render with 32 subframes 200 updates later: {np.mean([x['token_cos']['overhead'] for x in b]):.3f}, {np.mean([x['pixel_mean_abs'] for x in b]):.2f}; "
              f"stop logit differs by {np.abs(l[:, :, 0] - l[:, :, 1]).mean():.2f} and {np.abs(l[:, :, 0] - l[:, :, 2]).mean():.2f} on average")


def sortframes(fn="render_noise_probe_seed100_p6_jpeg.json,render_noise_probe_seed100_p6_jpeg_b.json", *specs):
    """Table rows from the render probe with the JPEG variant: per model the share of the renderings of a pair that
    are right with the frames encoded as rendered and after the JPEG round trip of the datasets, the difference,
    the renderings right with only one of the two, and the share of pairs in which two renders give another outcome
    (percentile bootstrap over the pairs, 2000 draws); then the closed-loop episodes completed with frames as
    rendered and compressed (eval_sort_main_seed100.json and eval_sort_main_seed100_jpeg.json), where run.
    fn: one probe file or several separated by commas (every run of the probe has its own renders; a model is taken
    from the first file that contains it, and the comment of its row names the file).
    specs: label=run:training pairs (default: the fifteen models of the two probe runs)."""
    from itertools import combinations
    specs = specs or ("P + G=sort_m1_s0:1082", "P + G + D + R=sort_m2_s0:1082", "Last model=sort_m4_s0:1082", "Last model, seed 1=sort_m4_s1:1082",
                      "Last model, seed 2=sort_m4_s2:1082", "Last model=sort_m4_3k_s0:2146", r"\quad + K=sort_m7_s0:1082", r"\quad + K, seed 1=sort_m7_s1:1082",
                      r"\quad + K=sort_m7_3k_s0:2146", r"\quad + K + T=sort_m8_s0:1082", r"\quad + K + T, seed 1=sort_m8_s1:1082", r"\quad + K + T=sort_m8_3k_s0:2146",
                      r"\quad + K + T + A=sort_m10_s0:1082", r"\quad + K + T + A, own index=sort_m12_s0:1082", r"\quad + K + T, gate $\times$3=sort_m11_s0:1082")
    files = []
    for f in fn.split(","):
        d = load(R / f)
        if d is None: continue
        E = d["episodes"]; n = len(E)
        files.append((f, E, list(combinations(range(d["passes"]), 2)), np.random.default_rng(0).integers(0, n, size=(2000, n))))
    for spec in specs:
        label, rest = spec.rsplit("=", 1); run, pairs = rest.split(":")
        hit = [x for x in files if run in x[1][0]["episode_right"]]
        if not hit:
            print(f"% {run}: in none of the probe files"); continue
        f, E, pp, boot = hit[0]
        def ci(per_ep):
            m = np.asarray(per_ep, float)[boot].mean(1); return f"{np.percentile(m, 2.5):.2f}--{np.percentile(m, 97.5):.2f}"
        r = np.array([e["episode_right"][run] for e in E], bool); j = np.array([e["jpeg"]["episode_right"][run] for e in E], bool)
        dis = np.mean([r[:, a] != r[:, b] for a, b in pp], axis=0); jdis = np.mean([j[:, a] != j[:, b] for a, b in pp], axis=0)
        cl = []
        for f_ in ("eval_sort_main_seed100.json", "eval_sort_main_seed100_jpeg.json"):
            c = load(R / run / f_)
            cl.append(f"{sum(x['verdict']['success'] for x in c['episodes']['informative'])}" if c and c["episodes"].get("informative") else "--")
        better, worse = int((j.sum(1) > r.sum(1)).sum()), int((j.sum(1) < r.sum(1)).sum())
        print(f"{label} & {pairs} & {r.mean():.2f} & {j.mean():.2f} & {(j.mean(1) - r.mean(1)).mean():+.2f} ({ci(j.mean(1) - r.mean(1))}) & {int((r & ~j).sum())} & {int((j & ~r).sum())} & {dis.mean():.2f} & {jdis.mean():.2f} & {cl[0]} & {cl[1]} \\\\"
              f"   % {run} ({f}): right as rendered {r.mean():.3f} ({ci(r.mean(1))}), compressed {j.mean():.3f} ({ci(j.mean(1))}), difference {(j.mean(1) - r.mean(1)).mean():+.3f}; pairs with more renders right compressed {better}, fewer {worse}, sign test p = {mcnemar(better, worse):.4f}; "
              f"two renders differ {dis.mean():.3f} ({ci(dis)}) and {jdis.mean():.3f} ({ci(jdis)}), change {(jdis - dis).mean():+.3f} ({ci(jdis - dis)})")


def sortmatched(*runs):
    """Closed-loop sorting with the frames compressed as in the datasets (eval_sort_main_seed100_jpeg.json,
    scripts/eval_sort.py --jpeg 92) against the run of the same model on the same episodes with the frames encoded
    as rendered (eval_sort_main_seed100.json): completed episodes of each, episodes gained and lost, exact McNemar
    test, failure reasons, episodes in which nothing was moved, and the count on the scenes that the scripted
    executor completes with the true decisions. Then the runs with compressed frames against each other."""
    from collections import Counter
    from itertools import combinations
    runs = runs or ("sort_m1_s0", "sort_m2_s0", "sort_m4_s0", "sort_m4_3k_s0", "sort_m7_s0", "sort_m7_3k_s0", "sort_m8_s0", "sort_m8_s1", "sort_m8_3k_s0", "sort_m10_s0", "sort_m12_s0")
    scr = load(R / "sort_m1_s0" / "eval_sort_main_seed100.json"); scr = scr["episodes"].get("scripted") if scr else None
    def desc(e):
        k = sum(x["verdict"]["success"] for x in e); lo, hi = wilson(k, len(e)); pr = k / len(e)
        by = {}
        for x in e:
            by.setdefault(min(x["n_sortable"], 3), []).append(x["verdict"]["success"])
        t = f"{k}/{len(e)} ({pr:.2f}, {lo:.2f}--{hi:.2f}); failures {dict(Counter(x['verdict']['reason'] for x in e if not x['verdict']['success']))}; right object set {sum(x['correct_set'] for x in e)}; nothing moved in {sum(not x['moved'] for x in e)}"
        t += "; by objects to sort (3 = three or four) " + ", ".join(f"{a}: {sum(v)}/{len(v)}" for a, v in sorted(by.items()))
        if scr:
            ok = [i for i, x in enumerate(scr[: len(e)]) if x["verdict"]["success"]]
            t += f"; on the {len(ok)} scenes the scripted executor completes {sum(e[i]['verdict']['success'] for i in ok)}, on its other {len(e) - len(ok)} {sum(x['verdict']['success'] for i, x in enumerate(e) if i not in ok)}"
        return t
    have = {}
    for run in runs:
        b = load(R / run / "eval_sort_main_seed100_jpeg.json")
        if not b or not b["episodes"].get("informative"):
            continue
        eb = b["episodes"]["informative"]; have[run] = eb
        print(f"% {run}, frames compressed (JPEG {b.get('jpeg')}): {desc(eb)}")
        a = load(R / run / "eval_sort_main_seed100.json")
        if a and a["episodes"].get("informative"):
            ea = a["episodes"]["informative"]
            assert len(ea) == len(eb) and all(x["instruction"] == y["instruction"] for x, y in zip(ea, eb)), "not the same episodes"
            g = sum(1 for x, y in zip(ea, eb) if y["verdict"]["success"] and not x["verdict"]["success"]); l = sum(1 for x, y in zip(ea, eb) if x["verdict"]["success"] and not y["verdict"]["success"])
            print(f"%   as rendered: {desc(ea)}")
            print(f"%   compressed against as rendered: gained {g}, lost {l}, exact McNemar p = {mcnemar(g, l):.3f}; reasons (as rendered, compressed) of the episodes that differ: "
                  f"{Counter((x['verdict']['reason'], y['verdict']['reason']) for x, y in zip(ea, eb) if x['verdict']['success'] != y['verdict']['success']).most_common()}")
            dec = lambda e: sum(1 for x in e if not x["verdict"]["success"] and x["verdict"]["reason"] != "toppled")
            print(f"%   failures that are not a toppled cylinder: as rendered {dec(ea)}, compressed {dec(eb)}")
    for a, b in combinations(have, 2):
        ea, eb = have[a], have[b]
        if len(ea) != len(eb) or any(x["instruction"] != y["instruction"] for x, y in zip(ea, eb)):
            continue
        g = sum(1 for x, y in zip(ea, eb) if y["verdict"]["success"] and not x["verdict"]["success"]); l = sum(1 for x, y in zip(ea, eb) if x["verdict"]["success"] and not y["verdict"]["success"])
        print(f"% compressed frames, {a} {sum(x['verdict']['success'] for x in ea)} against {b} {sum(x['verdict']['success'] for x in eb)}: only {b} {g}, only {a} {l}, exact McNemar p = {mcnemar(g, l):.5f}")


def sortmatchedlogits(fn="render_noise_probe_seed100_p6_jpeg.json", *runs):
    """Are the frames of the closed loop, once compressed as in the datasets, like the frames that training shows?
    The closed-loop runs with compressed frames record the stop logit of every decision; the render probe has, for
    the same pairs, the logits on six renders of every frame of the episode as the datasets render it (objects
    teleported in the generator's order, nothing executed), compressed in the same way. A closed-loop frame is
    compared with the probe's frame only where the robot has moved the same objects in the same order (the first frame
    always). Printed per run: the difference of the closed-loop logit from the mean of the probe's renders, for
    first, middle and last frames, its SD and t statistic, and the share of frames more than two of the probe's
    SDs away (about 0.12 is expected for a seventh draw against six)."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    from openarm_isaac import sorting as S
    d = load(R / fn); E = d["episodes"]
    runs = runs or tuple(Path(c).parent.name for c in d["checkpoints"])
    rng = np.random.default_rng(d["seed"]); pairs = [S.sample_sorting_pair(rng) for _ in range(len(E))]
    assert all(pairs[i][0].instruction() == E[i]["instruction"] for i in range(len(E))), "not the pairs of the probe"
    pooled, n_models = {"first": [], "middle": [], "last": []}, 0
    for m in runs:
        c = load(R / m / "eval_sort_main_seed100_jpeg.json")
        if not c or not c["episodes"].get("informative") or m not in E[0]["jpeg"]["episode_right"]:
            continue
        rows = {"first": [], "middle": [], "last": []}; n_models += 1
        for i, x in enumerate(c["episodes"]["informative"]):
            assert x["instruction"] == E[i]["instruction"], "not the same episodes"
            order = [o for o, _ in pairs[i][1].steps()]; jd = E[i]["jpeg"]["decisions"]; sl = x["stop_logits"]
            for j in range(min(len(sl), len(jd[0]))):
                if x["moved"][:j] != order[:j]:
                    break
                pr = [jd[k][j][m]["stop_logit"] for k in range(len(jd))]
                rows["first" if j == 0 else "last" if j == len(jd[0]) - 1 else "middle"].append((sl[j] - np.mean(pr), abs(sl[j] - np.mean(pr)) > 2 * np.std(pr, ddof=1), sl[j] > 0, np.mean(pr) > 0))
        out = []
        for k, v in rows.items():
            v = np.array(v, float)
            if len(v) > 1:
                out.append(f"{k} frames (n {len(v)}): {v[:, 0].mean():+.2f} (SD {v[:, 0].std(ddof=1):.2f}, t {v[:, 0].mean() / (v[:, 0].std(ddof=1) / np.sqrt(len(v))):+.1f}; more than 2 SD away {v[:, 1].mean():.2f}; stops {int(v[:, 2].sum())} in closed loop, {int(v[:, 3].sum())} by the probe's mean)")
        print(f"% {m}, stop logit in closed loop minus the mean of the probe's six compressed renders of the same frame: " + "; ".join(out))
        for k, v in rows.items():
            pooled[k] += [r[0] for r in v]
    if n_models > 1:
        print(f"% the {n_models} models together: " + "; ".join(f"{k} frames (n {len(v)}): {np.mean(v):+.2f} (SD {np.std(v, ddof=1):.2f}, t {np.mean(v) / (np.std(v, ddof=1) / np.sqrt(len(v))):+.1f})" for k, v in pooled.items() if len(v) > 1))


def relrender(fn="rel_render_probe_seed100.json"):
    """Relational decisions on repeated renders of one pair, with the frames encoded as rendered and compressed as in
    the datasets (scripts/rel_render_probe.py): per model the decisions right (cylinder and goal within 2 cm), the
    right cylinders, the goals within 2 cm and the median goal error for both encodings, the difference with a
    percentile-bootstrap interval over the pairs (2000 draws), pairs with more and with fewer renders right (sign
    test), the share of pairs in which two renders give another outcome, and the token cosines. Where a closed-loop
    run with --modes informative and the same seed exists, its decisions on the same pairs are added."""
    from itertools import combinations
    d = load(R / fn); E = d["episodes"]; P = d["passes"]; n = len(E); pp = list(combinations(range(P), 2))
    boot = np.random.default_rng(0).integers(0, n, size=(2000, n))
    def ci(per_ep):
        v = np.asarray(per_ep, float)[boot].mean(1); return f"{np.percentile(v, 2.5):.3f}--{np.percentile(v, 97.5):.3f}"
    print(f"% {fn}: {n} pairs, {P} renders each, JPEG quality {d['jpeg']}; token cosine of a frame with its compressed version: " + ", ".join(f"{c} {np.mean([e['token_cos']['raw_jpeg'][c] for e in E]):.3f}" for c in E[0]["token_cos"]["raw_jpeg"])
          + ("; between two renders as rendered: overhead " + f"{np.mean([e['token_cos']['pass0_pass1_raw']['overhead'] for e in E]):.3f}, compressed {np.mean([e['token_cos']['pass0_pass1_jpeg']['overhead'] for e in E]):.3f}" if P > 1 else ""))
    models = list(E[0]["decisions"]["raw"][0]); tot = {}
    for kind in ("raw", "jpeg"):   # the models together: per pair the share of its renders and models that are right
        ok = np.array([[[e["decisions"][kind][k][m]["pick_correct"] and e["decisions"][kind][k][m]["goal_err_cm"] < 2.0 for k in range(P)] for m in models] for e in E], bool)
        err = np.array([[[e["decisions"][kind][k][m]["goal_err_cm"] for k in range(P)] for m in models] for e in E], float)
        tot[kind] = (ok, err)
    r, j = tot["raw"][0].reshape(n, -1), tot["jpeg"][0].reshape(n, -1)
    better, worse = int((j.sum(1) > r.sum(1)).sum()), int((j.sum(1) < r.sum(1)).sum())
    print(f"% the {len(models)} models together: decisions right as rendered {int(r.sum())}/{r.size} ({r.mean():.3f}, {ci(r.mean(1))}), compressed {int(j.sum())}/{j.size} ({j.mean():.3f}, {ci(j.mean(1))}), difference {(j.mean(1) - r.mean(1)).mean():+.3f} ({ci(j.mean(1) - r.mean(1))}); "
          f"pairs with more decisions right compressed {better}, fewer {worse} (sign test p = {mcnemar(better, worse):.4f}); median goal error {np.median(tot['raw'][1]):.2f} cm as rendered, {np.median(tot['jpeg'][1]):.2f} cm compressed; "
          f"goal error of one decision, compressed minus as rendered: {(tot['jpeg'][1] - tot['raw'][1]).mean():+.3f} cm ({ci((tot['jpeg'][1] - tot['raw'][1]).reshape(n, -1).mean(1))})")
    for m in models:
        A = {}
        for kind in ("raw", "jpeg"):
            pick = np.array([[e["decisions"][kind][k][m]["pick_correct"] for k in range(P)] for e in E], bool)
            err = np.array([[e["decisions"][kind][k][m]["goal_err_cm"] for k in range(P)] for e in E], float)
            A[kind] = (pick & (err < 2.0), pick, err)
        r, j = A["raw"][0], A["jpeg"][0]
        better, worse = int((j.sum(1) > r.sum(1)).sum()), int((j.sum(1) < r.sum(1)).sum())
        line = f"% {m}: decisions right as rendered {int(r.sum())}/{r.size} ({r.mean():.3f}, {ci(r.mean(1))}), compressed {int(j.sum())}/{j.size} ({j.mean():.3f}, {ci(j.mean(1))}), difference {(j.mean(1) - r.mean(1)).mean():+.3f} ({ci(j.mean(1) - r.mean(1))}); renders right only as rendered {int((r & ~j).sum())}, only compressed {int((j & ~r).sum())}; pairs with more renders right compressed {better}, fewer {worse} (sign test p = {mcnemar(better, worse):.4f})"
        for kind, lab in (("raw", "as rendered"), ("jpeg", "compressed")):
            ok, pick, err = A[kind]
            line += f"; {lab}: right cylinder {pick.mean():.3f}, goal within 2 cm {(err < 2.0).mean():.3f}, median goal error {np.median(err):.2f} cm, 95th percentile {np.percentile(err, 95):.2f} cm"
            if P > 1:
                line += f", two renders give another outcome in {np.mean([ok[:, a] != ok[:, b] for a, b in pp]):.3f} of the pairs"
        print(line)
        c = load(R / m / "eval_main_seed100.json") if d.get("seed") == 100 else None   # the closed-loop runs drew their pairs from seed 100
        if c and list(c["episodes"]) == ["informative"]:
            ce = c["episodes"]["informative"]; k = min(len(ce), n)
            dec = [x["pick_correct"] and x["goal_err_cm"] < 2.0 for x in ce[:k]]
            print(f"%   closed loop with frames as rendered, the first {k} pairs: decisions right {sum(dec)}/{k}, completed {sum(x['verdict']['success'] for x in ce[:k])}/{k}; the probe on these pairs: as rendered {r[:k].mean():.3f}, compressed {j[:k].mean():.3f}")
            cj = load(R / m / "eval_main_seed100_jpeg.json")
            if cj:
                cje = cj["episodes"]["informative"][:k]; decj = [x["pick_correct"] and x["goal_err_cm"] < 2.0 for x in cje]
                g = sum(1 for a, b in zip(dec, decj) if b and not a); l = sum(1 for a, b in zip(dec, decj) if a and not b)
                gs = sum(1 for a, b in zip(ce[:k], cje) if b["verdict"]["success"] and not a["verdict"]["success"]); ls = sum(1 for a, b in zip(ce[:k], cje) if a["verdict"]["success"] and not b["verdict"]["success"])
                print(f"%   closed loop with compressed frames: decisions right {sum(decj)}/{len(cje)} (gained {g}, lost {l}, exact McNemar p = {mcnemar(g, l):.3f}), completed {sum(x['verdict']['success'] for x in cje)}/{len(cje)} (gained {gs}, lost {ls}, p = {mcnemar(gs, ls):.3f})")


def relrenderpool(*fns):
    """The two encodings over several runs of the relational render probe together (default: the pairs of the
    closed-loop seed and the pairs of the test split): per pair the share of its renders and models that are right
    as rendered and compressed; difference with a percentile-bootstrap interval over all pairs (2000 draws), sign
    test over the pairs, and the same per run of the probe."""
    fns = fns or ("rel_render_probe_seed100.json", "rel_render_probe_seed3.json")
    R_, J_ = [], []
    for fn in fns:
        d = load(R / fn); E = d["episodes"]; P = d["passes"]; models = list(E[0]["decisions"]["raw"][0])
        ok = lambda kind: np.array([[e["decisions"][kind][k][m]["pick_correct"] and e["decisions"][kind][k][m]["goal_err_cm"] < 2.0 for k in range(P) for m in models] for e in E], bool)
        r, j = ok("raw"), ok("jpeg"); R_.append(r.mean(1)); J_.append(j.mean(1))
        print(f"% {fn}: {len(E)} pairs, {P} renders, {len(models)} models: as rendered {int(r.sum())}/{r.size} ({r.mean():.3f}), compressed {int(j.sum())}/{j.size} ({j.mean():.3f})")
    r, j = np.concatenate(R_), np.concatenate(J_); n = len(r)
    boot = np.random.default_rng(0).integers(0, n, size=(2000, n))
    ci = lambda v: (lambda m: f"{np.percentile(m, 2.5):.3f} to {np.percentile(m, 97.5):.3f}")(np.asarray(v, float)[boot].mean(1))
    better, worse = int((j > r).sum()), int((j < r).sum())
    print(f"% together, {n} pairs (every pair with the same weight): as rendered {r.mean():.3f} ({ci(r)}), compressed {j.mean():.3f} ({ci(j)}), difference {(j - r).mean():+.3f} ({ci(j - r)}); "
          f"pairs better compressed {better}, worse {worse} (sign test p = {mcnemar(better, worse):.4f})")


def relsplit(fn="rel_render_probe_seed3.json", split="test"):
    """Fresh renders of the pairs of a stored relational split against the stored frames of the same pairs.
    scripts/rel_render_probe.py with the seed of the split regenerates its pairs (seed 3: data/rel_test); the
    decisions on the stored frames are the rows of icl.eval_rel_rows (<run>/eval_<split>_rows.json). Per model: the
    decisions right (cylinder and goal within 2 cm) on the stored frames and on every render with both encodings,
    the pairs right with only one of the two (exact McNemar, per render), the paired difference of the goal error
    with a percentile-bootstrap interval over the pairs (2000 draws), and the pairs wrong on the stored frames with
    what the renders give there. Then the same for the models together."""
    d = load(R / fn); E = d["episodes"]; P = d["passes"]; n = len(E)
    names = [Path(c).parent.name for c in d["checkpoints"]]
    ok = lambda r: r["pick_correct"] and r["goal_err_cm"] < 2.0
    boot = np.random.default_rng(0).integers(0, n, size=(2000, n))
    ci = lambda v, f="{:.3f}": (lambda m: f.format(np.percentile(m, 2.5)) + " to " + f.format(np.percentile(m, 97.5)))(np.asarray(v, float)[boot].mean(1))
    pooled = {"stored": [], "jpeg": [], "raw": []}
    for name in names:
        rows = load(R / name / f"eval_{split}_rows.json")
        if rows is None:
            print(f"% {name}: no eval_{split}_rows.json (python -m icl.eval_rel_rows)"); continue
        st = {r["pair"]: r for r in rows["rows"]}
        assert len(st) >= n and all(e["ep"] in st for e in E), "the probe has pairs that the split does not have"
        s_ok = np.array([bool(st[e["ep"]]["pick_obj_ok"] and st[e["ep"]]["goal_err_m"] < 0.02) for e in E]); gs = np.array([100 * st[e["ep"]]["goal_err_m"] for e in E])
        pooled["stored"].append(s_ok)
        print(f"% {name}, {n} pairs of the {split} split: stored frames {int(s_ok.sum())}/{n} ({s_ok.mean():.3f}), right cylinder {sum(st[e['ep']]['pick_obj_ok'] for e in E)}, "
              f"goal within 2 cm {sum(st[e['ep']]['goal_err_m'] < 0.02 for e in E)}, median goal error {np.median(gs):.2f} cm")
        for kind, lab in (("jpeg", "rendered anew, compressed"), ("raw", "rendered anew, as rendered")):
            f_ok = np.array([[ok(e["decisions"][kind][k][name]) for k in range(P)] for e in E], bool)
            ge = np.array([[e["decisions"][kind][k][name]["goal_err_cm"] for k in range(P)] for e in E], float)
            pc = np.array([[e["decisions"][kind][k][name]["pick_correct"] for k in range(P)] for e in E], bool)
            pooled[kind].append(f_ok)
            mc = "; ".join(f"render {k}: only stored {int((s_ok & ~f_ok[:, k]).sum())}, only render {int((~s_ok & f_ok[:, k]).sum())}, p = {mcnemar(int((s_ok & ~f_ok[:, k]).sum()), int((~s_ok & f_ok[:, k]).sum())):.3f}" for k in range(P))
            print(f"%   {lab}: right per render {f_ok.sum(0).tolist()} ({f_ok.mean():.3f}), difference to the stored frames {f_ok.mean() - s_ok.mean():+.3f} ({ci(f_ok.mean(1) - s_ok)}); right cylinder {pc.sum(0).tolist()}, "
                  f"goal within 2 cm {(ge < 2.0).sum(0).tolist()}, median goal error {np.median(ge):.2f} cm, paired difference of the goal error {np.mean(ge.mean(1) - gs):+.3f} cm ({ci(ge.mean(1) - gs)}); {mc}")
        bad = [e["ep"] for e, o in zip(E, s_ok) if not o]
        print(f"%   pairs wrong on the stored frames: " + "; ".join(f"{i} (stored goal error {gs[i]:.1f} cm, cylinder {'right' if st[i]['pick_obj_ok'] else 'wrong'}; compressed renders "
              + "".join("+" if ok(E[i]["decisions"]["jpeg"][k][name]) else "-" for k in range(P)) + ")" for i in bad))
    if len(pooled["stored"]) > 1:
        s_all = np.mean(pooled["stored"], axis=0)
        print(f"% the {len(pooled['stored'])} models together: stored frames {int(np.sum(pooled['stored']))}/{n * len(pooled['stored'])} ({s_all.mean():.3f}, {ci(s_all)})")
        for kind, lab in (("jpeg", "compressed"), ("raw", "as rendered")):
            f_all = np.mean([x.mean(1) for x in pooled[kind]], axis=0)
            better = int((f_all > s_all).sum()); worse = int((f_all < s_all).sum())
            print(f"%   rendered anew, {lab}: {int(np.sum(pooled[kind]))}/{n * P * len(pooled[kind])} ({f_all.mean():.3f}, {ci(f_all)}), difference to the stored frames {f_all.mean() - s_all.mean():+.3f} ({ci(f_all - s_all)}); "
                  f"pairs better on the renders {better}, worse {worse} (sign test p = {mcnemar(better, worse):.4f})")


def relheads(split="test", steps="8k"):
    """Action heads against the pointer heads on the relational test split (icl.train_heads; three seeds each, the
    settings of the main pointer runs). Per head the columns of `main` as mean and standard deviation over the seeds,
    then the relation swap and the median goal error; per seed the queries with the right object and the goal within
    2 cm; last, pooled over the seeds (seed i against seed i, the same 300 queries), the queries only one head gets
    right and the exact McNemar test against the pointer heads. steps="24k": the runs trained three times as long
    (seed 0 of each: main_m1_24k_s0 with icl.train, head_regress_24k_s0 and head_flow_24k_s0). steps="qft": the frozen
    encoder (the main pointer runs) against query-side fine-tuning of its last blocks (icl.train_qft) at two encoder
    learning rates; the comments add the cosine of the fine-tuned query tokens with the cached ones. steps="objtok":
    the pointer heads against the object-token arm (icl.object_tokens) with and without the pointer-and-match pathway."""
    if steps == "objtok":   # icl.object_tokens: the oracle's model on frozen image tokens at the simulator's object positions
        groups = [("Pointer + match, patch tokens", ["gate_m1_ptr_s0", "main_m1_s1", "main_m1_s2"]), ("Object tokens + match", ["objtok_match_s0", "objtok_match_s1", "objtok_match_s2"]),
                  ("Object tokens, no pathway, 8k", ["objtok_plain_s0"]), ("Object tokens, no pathway, 24k", ["objtok_plain_24k_s0", "objtok_plain_24k_s1", "objtok_plain_24k_s2"]),
                  ("Object tokens, no pathway, 60k schedule", ["objtok_plain_60k_s0"])]
    elif steps == "qft":
        groups = [("Frozen encoder", ["gate_m1_ptr_s0", "main_m1_s1", "main_m1_s2"]), ("Query side fine-tuned, encoder lr 3e-5", ["qft_s0", "qft_s1", "qft_s2"]),
                  ("Query side fine-tuned, encoder lr 1e-5", ["qft_lr1e5_s0", "qft_lr1e5_s1", "qft_lr1e5_s2"])]
    elif steps == "24k":
        groups = [("Pointer heads, 24k", ["main_m1_24k_s0"]), ("Regression head, 24k", ["head_regress_24k_s0"]), ("Flow-matching head, 24k", ["head_flow_24k_s0"])]
    else:
        groups = [("Pointer heads", ["gate_m1_ptr_s0", "main_m1_s1", "main_m1_s2"]), ("Regression head", ["head_regress_s0", "head_regress_s1", "head_regress_s2"]),
                  ("Flow-matching head", ["head_flow_s0", "head_flow_s1", "head_flow_s2"])]
    keys = [("all", "pick_obj_acc"), ("all", "pick_obj_acc_multi"), ("all", "goal_within_2cm"), ("all", "both_obj_ok"), ("held_out", "both_obj_ok"), ("swap", "pick_follow")]
    def res(run):
        return load(R / run / f"eval_{split}.json") or load(R / f"{run}.{split}.json")
    def ok(run):
        d = load(R / run / f"eval_{split}_rows.json")
        return None if d is None else [bool(r["pick_obj_ok"] and r["goal_err_m"] < 0.02) for r in d["rows"]]
    base = [ok(r) for r in groups[0][1]]
    for name, runs in groups:
        rs = [(n, res(n)) for n in runs]; rs = [(n, r) for n, r in rs if r]
        if not rs:
            print(f"% {name}: no results"); continue
        cells = []
        for g, k in keys:
            v = [r[g][k] for _, r in rs if r.get(g) and r[g].get(k) is not None]
            cells.append("--" if not v else (f"{np.mean(v):.2f}" if len(v) == 1 else f"{np.mean(v):.2f} $\\pm$ {np.std(v, ddof=1):.2f}"))
        print(" & ".join([name + f" ({len(rs)} seed{'s' if len(rs) > 1 else ''})"] + cells) + r" \\")
        rel = [r["swap"]["rel_follow"] for _, r in rs if r.get("swap")]; med = [r["all"]["goal_err_cm_median"] for _, r in rs]
        cc = [r["cache_cosine"] for _, r in rs if r.get("cache_cosine") is not None]
        print(f"%   relation swap followed {', '.join(f'{x:.3f}' for x in rel)}; median goal error (cm) {', '.join(f'{x:.2f}' for x in med)}; steps of best.pt {[r['step'] for _, r in rs]}"
              + (f"; query tokens against the cache, cosine {', '.join(f'{x:.3f}' for x in cc)}" if cc else ""))
        print("%   right (object and goal within 2 cm) per seed: " + ", ".join(f"{n} {sum(o)}/{len(o)}" for n in runs for o in [ok(n)] if o is not None))
        if name != groups[0][0]:
            only_a = only_b = 0
            for a, b in zip(base, [ok(n) for n in runs]):
                if a is None or b is None: continue
                only_a += sum(x and not y for x, y in zip(a, b)); only_b += sum(y and not x for x, y in zip(a, b))
            print(f"%   pooled against the pointer heads: only the pointer heads {only_a}, only the {name.lower()} {only_b}, exact McNemar p = {mcnemar(only_a, only_b):.4f}")


def qftplain(split="test"):
    """The unchanged relational model (no pointer-and-match pathway, 20k steps) with the query side of the encoder
    fine-tuned (icl.train_qft, encoder lr 1e-5, runs qft_plain_lr1e5_s<i>) against the frozen encoder with the same
    seed (gate_m0_linear_s0, main_m0_s1, main_m0_s2): a row as in the main table (mean and standard deviation over the
    seeds run), the per-seed rows, the paired comparison seed against seed, pooled, over all, held-out and seen
    colour-relation combinations (rows of icl.eval_rel_rows), the validation pick on queries with two or more legal
    cylinders and the swap test per 1000 steps, and the training pick loss (mean over each 1000 steps) of every run;
    then the held-out queries of the pathway model, frozen against fine-tuned."""
    import re
    keys = [("all", "pick_obj_acc"), ("all", "pick_obj_acc_multi"), ("all", "goal_within_2cm"), ("all", "both_obj_ok"), ("held_out", "both_obj_ok"), ("swap", "pick_follow")]
    pairs = [(fz, f"qft_plain_lr1e5_s{i}") for i, fz in enumerate(("gate_m0_linear_s0", "main_m0_s1", "main_m0_s2"))]
    pairs = [(fz, fq) for fz, fq in pairs if (R / fq / f"eval_{split}_rows.json").exists()]
    fts = [load(R / fq / f"eval_{split}.json") for _, fq in pairs]
    cells = []
    for g, k in keys:
        v = [r[g][k] for r in fts]
        cells.append(f(v[0]) if len(v) == 1 else f"{np.mean(v):.2f} $\\pm$ {np.std(v, ddof=1):.2f}")
    print(" & ".join([f"Unchanged, query side fine-tuned, 20k" + (f" ({len(fts)} seeds)" if len(fts) > 1 else "")] + cells) + r" \\"
          + "   % best.pt steps " + ", ".join(str(r["step"]) for r in fts) + "; query tokens against the cache, cosine " + ", ".join(f"{r.get('cache_cosine', float('nan')):.3f}" for r in fts))
    for (fz, fq), r in zip(pairs, fts):
        z = load(R / f"{fz}.{split}.json")
        print(f"%   {fq} (best step {r['step']}): " + ", ".join(f(r[g][k]) for g, k in keys) + f"  |  frozen {fz} (best step {z.get('step')}): " + ", ".join(f(z[g][k]) for g, k in keys))
    def rows(n):
        return {x["pair"]: (x["pick_obj_ok"] and x["goal_err_m"] < 0.02, x["held_out"], x["pick_obj_ok"]) for x in json.loads((R / n / f"eval_{split}_rows.json").read_text())["rows"]}
    tot = {}
    for fz, fq in pairs:
        A, B = rows(fz), rows(fq)
        assert set(A) == set(B) and all(A[k][1] == B[k][1] for k in A)
        for name, sel in (("all", lambda k: True), ("held-out combinations", lambda k: A[k][1]), ("seen combinations", lambda k: not A[k][1])):
            ks = [k for k in A if sel(k)]
            c = (len(ks), sum(A[k][0] for k in ks), sum(B[k][0] for k in ks), sum(A[k][0] and not B[k][0] for k in ks), sum(B[k][0] and not A[k][0] for k in ks))
            print(f"%   {fq} against {fz}, {name} ({c[0]} queries): right frozen {c[1]}, fine-tuned {c[2]}; only frozen {c[3]}, only fine-tuned {c[4]}, exact McNemar p = {mcnemar(c[3], c[4]):.4f}")
            tot[name] = [a + b for a, b in zip(tot.get(name, [0] * 5), c)]
    if len(pairs) > 1:
        for name, c in tot.items():
            print(f"%   pooled over {len(pairs)} seeds, {name} ({c[0]} queries): right frozen {c[1]}, fine-tuned {c[2]}; only frozen {c[3]}, only fine-tuned {c[4]}, exact McNemar p = {mcnemar(c[3], c[4]):.4f}")
    for _, fq in pairs:
        lg = json.loads((R / fq / "log.json").read_text())
        print(f"%   {fq}, validation (k steps: pick with >=2 legal, swap followed):", ", ".join(f"{x['step'] // 1000}: {x['all']['pick_obj_acc_multi']:.2f} {x['swap']['pick_follow']:.2f}" for x in lg))
    for n, path in [(fz, R / f"{fz}.log") for fz, _ in pairs] + [(fq, R / fq / "train.log") for _, fq in pairs]:
        pk = [(int(l.split()[1]), float(m.group(1))) for l in path.read_text(errors="replace").splitlines() if l.startswith("step ")
              for m in [re.search(r"'pick': ([0-9.e-]+)", l)] if m]
        print(f"%   {n}, training pick loss per 1000 steps:", ", ".join(f"{k}: {np.mean([v for s_, v in pk if k * 1000 - 1000 < s_ <= k * 1000]):.2f}" for k in range(1, 21)))
    held = []
    for fz, fq in (("gate_m1_ptr_s0", "qft_lr1e5_s0"), ("main_m1_s1", "qft_lr1e5_s1"), ("main_m1_s2", "qft_lr1e5_s2")):
        a, b = rows(fz), rows(fq)
        held.append((sum(a[k][0] for k in a if a[k][1]), sum(b[k][0] for k in b if b[k][1]), sum(1 for k in a if a[k][1])))
    print("%   pointer + match, held-out combinations right (frozen, fine-tuned, of):", held)


def mcnemar(b, c):
    """Exact two-sided McNemar test from the two discordant counts."""
    from math import comb
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def sortpaired(run_a="sort_m1_s0", run_b="sort_m2_s0"):
    """Paired comparison of two sorting models in closed loop (same seeds, hence the same episodes): for the
    informative stage and for the three outcomes of the rule switch, successes of each, episodes only one of them
    solves, and the exact McNemar p-value. Also success by the number of objects to sort and the failure reasons of
    run_a's episodes under run_b."""
    from collections import Counter
    def paired(label, xa, xb):
        b = sum(1 for x, y in zip(xa, xb) if x and not y); c = sum(1 for x, y in zip(xa, xb) if y and not x)
        print(f"% {label}: {run_a} {sum(xa)}/{len(xa)}, {run_b} {sum(xb)}/{len(xb)}, only {run_a} {b}, only {run_b} {c}, exact McNemar p = {mcnemar(b, c):.3f}")
    for mode, fn in (("informative", "eval_sort_main_seed100.json"), ("no_demo", "eval_sort_controls_seed200.json"),
                     ("final_only", "eval_sort_controls_seed200.json"), ("wrong_demo", "eval_sort_controls_seed200.json")):
        da, db = load(R / run_a / fn), load(R / run_b / fn)
        if not da or not db or mode not in da["episodes"] or mode not in db["episodes"]:
            print(f"% {mode}: missing for one of the runs"); continue
        ea, eb = da["episodes"][mode], db["episodes"][mode]
        assert len(ea) == len(eb) and all(x["instruction"] == y["instruction"] for x, y in zip(ea, eb)), "not the same episodes"
        paired(mode, [x["verdict"]["success"] for x in ea], [x["verdict"]["success"] for x in eb])
        if mode == "informative":
            for run, e in ((run_a, ea), (run_b, eb)):
                by = {}
                for x in e:
                    by.setdefault(min(x["n_sortable"], 3), []).append(x["verdict"]["success"])
                print(f"%   {run} by objects to sort (3 = three or four): " + ", ".join(f"{k}: {sum(v)}/{len(v)}" for k, v in sorted(by.items()))
                      + f"; with an object in the wrong bin {sum(x['verdict']['wrong_bin'] > 0 for x in e)}; reasons {dict(Counter(x['verdict']['reason'] for x in e))}")
            print(f"%   reasons ({run_a}, {run_b}): {Counter((x['verdict']['reason'], y['verdict']['reason']) for x, y in zip(ea, eb)).most_common()}")
    da, db = load(R / run_a / "eval_sort_switch_seed400.json"), load(R / run_b / "eval_sort_switch_seed400.json")
    if da and db:
        ea, eb = da["episodes"]["switch"], db["episodes"]["switch"]
        assert len(ea) == len(eb) and all(x["instruction"] == y["instruction"] and x["instruction_b"] == y["instruction_b"] for x, y in zip(ea, eb)), "not the same pairs"
        for label, get in (("switch, both executions", lambda x: x["verdict"]["success"]), ("switch, own demonstration", lambda x: x["a"]["verdict"]["success"]),
                           ("switch, other rule", lambda x: x["b"]["verdict"]["success"])):
            paired(label, [get(x) for x in ea], [get(x) for x in eb])


if __name__ == "__main__":
    {"screen": screen, "oracle": oracle, "closed": lambda: closed(*sys.argv[2:3]), "closedseeds": closedseeds, "main": lambda: main(sys.argv[2] if len(sys.argv) > 2 else "test"),
     "sort": lambda: sort(sys.argv[2] if len(sys.argv) > 2 else "test"), "sortclosed": lambda: sortclosed(*sys.argv[2:3]),
     "sortswitch": lambda: sortswitch(*sys.argv[2:]), "sorterrors": lambda: sorterrors(*sys.argv[2:]), "sortpicks": lambda: sortpicks(*sys.argv[2:]), "sortclosedcmp": lambda: sortclosedcmp(*sys.argv[2:]), "sortstoprule": lambda: sortstoprule(*sys.argv[2:]),
     "sortseeds": lambda: sortseeds(*sys.argv[2:]), "relheads": lambda: relheads(*sys.argv[2:]), "qftplain": lambda: qftplain(*sys.argv[2:]), "sortpaired": lambda: sortpaired(*sys.argv[2:]),
     "sortstops": lambda: sortstops(*sys.argv[2:]), "sort2": lambda: sort2(*sys.argv[2:]),
     "sortheld": lambda: sortheld(*sys.argv[2:]), "sortsteps": lambda: sortsteps(*sys.argv[2:]),
     "physdemo": lambda: physdemo(*sys.argv[2:]), "sortsize": lambda: sortsize(*sys.argv[2:]),
     "sortsplits": lambda: sortsplits(*sys.argv[2:]), "sortprior": lambda: sortprior(*sys.argv[2:]),
     "sortphysdemo": lambda: sortphysdemo(*sys.argv[2:]), "sortevidence": lambda: sortevidence(*sys.argv[2:]),
     "sortclosedcount": lambda: sortclosedcount(*sys.argv[2:]), "sortstopwhy": lambda: sortstopwhy(*sys.argv[2:]),
     "sortnew": lambda: sortnew(*sys.argv[2:]), "sortcompare": lambda: sortcompare(*sys.argv[2:]), "sorttokennoise": lambda: sorttokennoise(*sys.argv[2:]),
     "sortstaycheck": lambda: sortstaycheck(*sys.argv[2:]), "sorthalfpick": lambda: sorthalfpick(*sys.argv[2:]),
     "sorttypematch": lambda: sorttypematch(*sys.argv[2:]), "sortabstain": lambda: sortabstain(*sys.argv[2:]),
     "sortallfail": lambda: sortallfail(*sys.argv[2:]), "sortdiffrule": lambda: sortdiffrule(*sys.argv[2:]), "sortstaygain": lambda: sortstaygain(*sys.argv[2:]),
     "sortcontrolmoves": lambda: sortcontrolmoves(*sys.argv[2:]), "sortsummary": lambda: sortsummary(*sys.argv[2:]),
     "sortrender": lambda: sortrender(*sys.argv[2:]), "sortframes": lambda: sortframes(*sys.argv[2:]),
     "sortmatched": lambda: sortmatched(*sys.argv[2:]), "sortmatchedlogits": lambda: sortmatchedlogits(*sys.argv[2:]),
     "relrender": lambda: relrender(*sys.argv[2:]), "relsplit": lambda: relsplit(*sys.argv[2:]), "relrenderpool": lambda: relrenderpool(*sys.argv[2:])}[sys.argv[1]]()
