"""Train the multi-step (sorting) in-context decision model on the sorting token cache.

python -m icl.train_sort <train_dir> <val_dir> --out runs/<name> [--steps 20000] [--max-pairs N] [--seed 0]
"""
import argparse, json, time
from pathlib import Path
import numpy as np
import torch
from .camera import CAM, TABLE_Z
from .sort_data import BIN_XY, HEIGHTS, PLACE_DZ, SortStepDataset
from .sort_model import SortICLModel, decode, loss_fn

BIN_SIZE = (0.12, 0.24)   # layout.SORT_BIN_SIZE


def in_bin(xy, b, margin=0.02):
    bx, by = BIN_XY[b]
    return abs(xy[0] - bx) <= BIN_SIZE[0] / 2 - margin and abs(xy[1] - by) <= BIN_SIZE[1] / 2 - margin


def snap_object(ex: dict, j: int, px) -> str:
    """Object of an execution record nearest (in the external image) to pixel px after j steps; objects already
    moved sit at their goals on the tray floor."""
    done = set(ex["order"][:j]); best, best_d = None, np.inf
    for n, o in ex["objects"].items():
        xy = ex["goals"][n] if n in done else o["xy"]
        q = CAM.project([xy[0], xy[1], TABLE_Z + (PLACE_DZ if n in done else 0.0) + HEIGHTS[o["kind"]] / 2])
        dist = float(np.linalg.norm(q - np.asarray(px)))
        if dist < best_d:
            best, best_d = n, dist
    return best


def collate(items):
    out = {}
    for k in items[0]:
        if k == "tokens":
            out[k] = {c: torch.stack([it[k][c] for it in items]) for c in items[0][k]}
        elif isinstance(items[0][k], torch.Tensor):
            out[k] = torch.stack([it[k] for it in items])
        else:
            out[k] = torch.tensor([it[k] for it in items])
    return out


@torch.no_grad()
def evaluate(model, ds, dev, batch=48):
    model.eval()
    dl = torch.utils.data.DataLoader(ds, batch_size=batch, shuffle=False, collate_fn=collate, num_workers=2)
    pick_tol_px = 0.02 / (1.05 / CAM.res)
    rows = []
    for b in dl:
        tokens = {c: t.to(dev) for c, t in b["tokens"].items()}
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model(tokens, b["frame_ids"].to(dev), b["valid"].to(dev))
        out = {k: v.float() for k, v in out.items()}
        d = decode(out, ds.grid, ds.ppx)
        stop_pred = (out["stop_logit"] > 0).cpu()
        pick_err = (d["pick"].cpu() - b["pick_px"]).norm(dim=-1)
        pick_ok = (out["pick_logits"].argmax(-1).cpu() == b["pick_idx"])
        for i in range(len(stop_pred)):
            stop = bool(b["stop"][i] > 0.5)
            r = {"pair": int(b["pair"][i]), "j": int(b["j"][i]), "held_out": bool(b["held_out"][i]), "stop": stop, "stop_pred": bool(stop_pred[i])}
            if not stop:
                h = float(b["obj_h"][i])
                gxy = CAM.unproject(d["goal"][i].cpu().numpy(), TABLE_Z + PLACE_DZ + h / 2)[:2]
                goal_xy = b["goal_xy"][i].numpy()
                r.update(pick_patch_ok=bool(pick_ok[i]), pick_err_px=float(pick_err[i]), goal_err_m=float(np.linalg.norm(gxy - goal_xy)),
                         goal_in_bin=bool(in_bin(gxy, "A" if in_bin(goal_xy, "A", 0) else "B")))
                r["step_ok"] = (not r["stop_pred"]) and r["pick_patch_ok"] and r["goal_err_m"] < 0.02
                # set-valued: any object still to be sorted is a correct pick, placed within 2 cm of its own slot
                ex = ds.pairs[r["pair"]]["demo" if bool(b["is_demo_scene"][i]) else "execution"]
                obj = snap_object(ex, r["j"], d["pick"][i].cpu().numpy())
                r["pick_valid"] = obj in ex["order"][r["j"]:]
                if r["pick_valid"]:
                    g_obj = CAM.unproject(d["goal"][i].cpu().numpy(), TABLE_Z + PLACE_DZ + HEIGHTS[ex["objects"][obj]["kind"]] / 2)[:2]
                    r["goal_err_set_m"] = float(np.linalg.norm(g_obj - np.array(ex["goals"][obj])))
                else:
                    r["goal_err_set_m"] = float("inf")
                r["step_ok_set"] = (not r["stop_pred"]) and r["pick_valid"] and r["goal_err_set_m"] < 0.02
            else:
                r["step_ok"] = r["stop_pred"]; r["step_ok_set"] = r["stop_pred"]
            rows.append(r)
    model.train()

    def summ(rs):
        if not rs: return {}
        acts = [r for r in rs if not r["stop"]]
        by_pair, by_pair_set = {}, {}
        for r in rs:
            by_pair.setdefault(r["pair"], []).append(r["step_ok"]); by_pair_set.setdefault(r["pair"], []).append(r["step_ok_set"])
        return {"n_steps": len(rs), "n_pairs": len(by_pair), "stop_acc": float(np.mean([r["stop"] == r["stop_pred"] for r in rs])),
                "pick_patch_acc": float(np.mean([r["pick_patch_ok"] for r in acts])), "pick_within_2cm": float(np.mean([r["pick_err_px"] < pick_tol_px for r in acts])),
                "goal_err_cm_median": float(100 * np.median([r["goal_err_m"] for r in acts])), "goal_within_2cm": float(np.mean([r["goal_err_m"] < 0.02 for r in acts])),
                "goal_in_bin": float(np.mean([r["goal_in_bin"] for r in acts])),
                "step_ok": float(np.mean([r["step_ok"] for r in rs])), "episode_ok": float(np.mean([all(v) for v in by_pair.values()])),
                "pick_valid": float(np.mean([r["pick_valid"] for r in acts])),
                "step_ok_set": float(np.mean([r["step_ok_set"] for r in rs])), "episode_ok_set": float(np.mean([all(v) for v in by_pair_set.values()]))}
    return {"all": summ(rows), "seen": summ([r for r in rows if not r["held_out"]]), "held_out": summ([r for r in rows if r["held_out"]])}, rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("train_dir"); ap.add_argument("val_dir"); ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=20000); ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4); ap.add_argument("--max-pairs", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--cams", default="overhead,wrist_left,wrist_right")
    ap.add_argument("--eval-every", type=int, default=1000); ap.add_argument("--d", type=int, default=256)
    ap.add_argument("--n-cross", type=int, default=4); ap.add_argument("--n-spatial", type=int, default=2)
    ap.add_argument("--fixed-pairs", action="store_true", help="no demo re-pairing and no demo scenes as queries (ablation)")
    ap.add_argument("--demo-pointer", action="store_true", help="pointer to the object moved at each demo step + appearance match on the pick")
    ap.add_argument("--goal-given-pick", action="store_true", help="condition the goal on the picked patch (label in training)")
    ap.add_argument("--ptr-weight", type=float, default=1.0)
    ap.add_argument("--dest-pointer", action="store_true", help="pointer to where each demo step put its object; the goal reads the matching step's destination")
    ap.add_argument("--rule-aug", type=float, default=0.0, help="probability of relabelling a frame under another demonstrated rule")
    ap.add_argument("--joint-stop", action="store_true", help="stop competes with the pick evidence (one softmax over patches + stop)")
    ap.add_argument("--app-context", action="store_true", help="appearance embedding sees the 3x3 neighbourhood of a patch")
    ap.add_argument("--local-pick", action="store_true", help="pick and stop read the match and the patch itself only (no cross-attended query tokens)")
    ap.add_argument("--stay-pointer", action="store_true",
                    help="pointer to the objects the demonstration left on the table; a query patch that matches one of them better "
                         "than any moved object loses pick evidence")
    ap.add_argument("--balance-stop", action="store_true",
                    help="weight the stop and pick losses so that, for every (steps of the demonstration, objects already sorted), stopping "
                         "and going on weigh the same: the two counts then say nothing about the decision (in the generated data they do)")
    ap.add_argument("--type-match", action="store_true",
                    help="also train the match projections on pairs of objects (query frame, first demo frame) labelled same type or not")
    ap.add_argument("--stay-gain", type=float, default=1.0, help="multiplies the gate of the stay pointer (SortICLModel.stay_gain)")
    ap.add_argument("--diff-match", action="store_true", help="with --stay-pointer: the pick adds match(moved) - match(left) instead of the gated match (SortICLModel.diff_match)")
    ap.add_argument("--nodemo-aug", type=float, default=0.0,
                    help="probability of showing a training sample a demonstration without a step (one frame) with the label stop")
    ap.add_argument("--nodemo-keep-id", action="store_true",
                    help="with --nodemo-aug: the last frame of the demonstration, shown alone, keeps its frame index (as the final-image control passes it)")
    ap.add_argument("--token-noise", type=float, default=0.0,
                    help="in training only, add to every frozen token noise of a random direction whose norm is this fraction of the token's "
                         "norm (as icl.eval_token_noise; 0.24 gives a token and its noisy version the cosine 0.973 of two renders of a frame)")
    a = ap.parse_args()
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    dev = "cuda"
    cams = a.cams.split(",")
    tr = SortStepDataset(a.train_dir, split="seen", cams=cams, max_pairs=a.max_pairs, repair=not a.fixed_pairs, demo_scenes=not a.fixed_pairs,
                         rule_aug=a.rule_aug, stay_labels=a.stay_pointer, type_labels=a.type_match, nodemo_aug=a.nodemo_aug, nodemo_keep_id=a.nodemo_keep_id)
    va = SortStepDataset(a.val_dir, split="all", cams=cams)
    grids = {c: tr.meta["cams"][c]["grid"] for c in cams}
    model = SortICLModel(in_dim=tr.meta["dim"], d=a.d, grids=grids, n_cross=a.n_cross, n_spatial=a.n_spatial,
                         demo_pointer=a.demo_pointer, goal_given_pick=a.goal_given_pick, dest_pointer=a.dest_pointer,
                         joint_stop=a.joint_stop, app_context=a.app_context, local_pick=a.local_pick, stay_pointer=a.stay_pointer,
                         type_match=a.type_match, stay_gain=a.stay_gain, diff_match=a.diff_match).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.steps, pct_start=0.05)
    dl = torch.utils.data.DataLoader(tr, batch_size=a.batch, shuffle=True, collate_fn=collate, num_workers=4, drop_last=True, persistent_workers=True)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    n_par = sum(p.numel() for p in model.parameters())
    (out / "config.json").write_text(json.dumps({**vars(a), "n_train_steps": len(tr), "n_val_steps": len(va), "params": n_par}, indent=1))
    print(f"train samples {len(tr)} (seen rules only), val samples {len(va)}, params {n_par / 1e6:.2f} M", flush=True)
    step, t0, log, best = 0, time.perf_counter(), [], -1.0
    seen = torch.ones(8, 8, 2)   # --balance-stop: running counts of (demo steps, objects already sorted, stop label), one pseudo-count each
    while step < a.steps:
        for b in dl:
            tokens = {c: t.to(dev, non_blocking=True) for c, t in b["tokens"].items()}
            if a.token_noise > 0:   # a fresh draw for every token of every frame, demonstration and query
                for c, t in tokens.items():
                    tf = t.float(); e = torch.randn_like(tf)
                    tokens[c] = (tf + e / e.norm(dim=-1, keepdim=True).clamp_min(1e-6) * tf.norm(dim=-1, keepdim=True) * a.token_noise).to(t.dtype)
            tgt = {k: b[k].to(dev) for k in ("pick_idx", "goal_idx", "pick_off", "goal_off", "stop", "dptr_idx", "gdst_idx", "stay_mask", "has_stay",
                                                "tm_q", "tm_d", "tm_qmask", "tm_dmask", "tm_same")}
            if a.balance_stop:   # weight 1 / (2 P(label | cell)): both labels of a cell weigh the same, a cell keeps its weight
                cell = (b["n_demo"].clamp(max=7), b["j"].clamp(max=7)); lab = b["stop"].long()
                seen.index_put_((*cell, lab), torch.ones(len(lab)), accumulate=True)
                tgt["w"] = (seen[cell].sum(-1) / (2 * seen[(*cell, lab)])).clamp(max=5.0).to(dev)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                o = model(tokens, b["frame_ids"].to(dev), b["valid"].to(dev), pick_idx=tgt["pick_idx"] if (a.goal_given_pick or a.dest_pointer) else None)
            loss, parts = loss_fn({k: v.float() for k, v in o.items()}, tgt, ptr_weight=a.ptr_weight)
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); step += 1
            if step % 100 == 0:
                print(f"step {step} loss {loss.item():.3f} {parts} {time.perf_counter() - t0:.0f}s", flush=True)
            if step % a.eval_every == 0 or step == a.steps:
                m, _ = evaluate(model, va, dev)
                log.append({"step": step, **m}); (out / "log.json").write_text(json.dumps(log, indent=1))
                print(f"  eval@{step}: all {m['all']} | held_out {m['held_out']}", flush=True)
                ck = {"model": model.state_dict(), "config": vars(a), "grids": grids, "step": step}
                if m["all"]["episode_ok_set"] >= best:   # any valid next object counts (the order is random)
                    best = m["all"]["episode_ok_set"]; torch.save(ck, out / "best.pt")
                torch.save(ck, out / "last.pt")
            if step >= a.steps:
                break


if __name__ == "__main__":
    main()
