"""Train the in-context decision model on cached tokens.

python -m icl.train <train_dir> <val_dir> --out runs/<name> [--steps 20000] [--max-pairs N] [--seed 0] [--cams overhead,wrist_left,wrist_right]
"""
import argparse, json, time
from pathlib import Path
import numpy as np
import torch
from .camera import CAM, CYL_HEIGHT, TABLE_Z
from .data import PairDataset
from .model import build_model, decode, loss_fn
from .action_heads import action_targets
from .data import feasible_cyls
from .diag import snap, swap_tests


def collate(items):
    out = {}
    for k in items[0]:
        if k in ("tokens", "cls"):
            out[k] = {c: torch.stack([it[k][c] for it in items]) for c in items[0][k]}
        elif isinstance(items[0][k], torch.Tensor):
            out[k] = torch.stack([it[k] for it in items])
        else:
            out[k] = torch.tensor([it[k] for it in items])
    return out


@torch.no_grad()
def evaluate(model, ds, dev, batch=64, pick_tol_px=None, swaps=True, eval_seed=0):
    """Score fixed pairs with repeatable sampling and preserve the training state."""
    device = torch.device(dev)
    device_type = device.type
    cuda_index = None
    if device_type == "cuda":
        cuda_index = device.index if device.index is not None else torch.cuda.current_device()
    devices = [cuda_index] if cuda_index is not None else []
    was_training = model.training
    with torch.random.fork_rng(devices=devices):
        torch.random.default_generator.manual_seed(eval_seed)
        if cuda_index is not None:
            with torch.cuda.device(cuda_index):
                torch.cuda.manual_seed(eval_seed)
        model.eval()
        try:
            dl = torch.utils.data.DataLoader(ds, batch_size=batch, shuffle=False, collate_fn=collate,
                                            num_workers=2 if device_type == "cuda" else 0)
            ppx = ds.ppx
            pick_tol_px = pick_tol_px or 0.02 / (1.05 / CAM.res)   # 2 cm at the nominal scale
            rows = []
            for b in dl:
                tokens = {c: t.to(dev) for c, t in b["tokens"].items()}
                with torch.autocast(device_type, dtype=torch.bfloat16, enabled=device_type == "cuda"):
                    out = model(tokens)
                out = {k: v.float() for k, v in out.items()}
                d = decode(out, ds.grid, ppx)
                pick_err = (d["pick"].cpu() - b["pick_px"]).norm(dim=-1)
                goal_xy = torch.from_numpy(CAM.unproject(d["goal"].cpu().numpy(), TABLE_Z + CYL_HEIGHT / 2)[:, :2]).float()
                goal_err = (goal_xy - b["goal_xy"]).norm(dim=-1)
                if "pick_logits" in out:
                    pick_ok = out["pick_logits"].argmax(-1).cpu() == b["pick_idx"]
                else:
                    cell = torch.floor(d["pick"].cpu() / ppx).long()
                    inside = ((cell >= 0) & (cell < ds.grid)).all(-1)
                    pick_ok = inside & (cell[:, 1] * ds.grid + cell[:, 0] == b["pick_idx"])
                pick_np = d["pick"].cpu().numpy()
                ptr_ok = None
                if "dptr_start_logits" in out:
                    ptr_ok = ((out["dptr_start_logits"].argmax(-1).cpu() == b["demo_start_idx"]) & (out["dptr_end_logits"].argmax(-1).cpu() == b["demo_end_idx"]))
                for i in range(len(pick_err)):
                    k, hi, c = int(b["pair"][i]), int(b["half_i"][i]), int(b["cyl"][i])
                    rec = ds.pairs[k]["demo" if hi == 0 else "execution"]
                    r = {"pair": k, "held_out": bool(b["held_out"][i]), "pick_patch_ok": bool(pick_ok[i]), "pick_err_px": float(pick_err[i]),
                         "goal_err_m": float(goal_err[i]), "pick_obj_ok": snap(ds, k, hi, pick_np[i]) == c,
                         "n_feasible": len(set(feasible_cyls(rec, b["goal_xy"][i].numpy())) | {c})}
                    if ptr_ok is not None:
                        r["demo_ptr_ok"] = bool(ptr_ok[i])
                    rows.append(r)

            def summ(rs):
                if not rs: return {}
                multi = [r for r in rs if r["n_feasible"] >= 2]
                m = {"n": len(rs), "pick_patch_acc": float(np.mean([r["pick_patch_ok"] for r in rs])),
                     "pick_within_2cm": float(np.mean([r["pick_err_px"] < pick_tol_px for r in rs])),
                     "pick_obj_acc": float(np.mean([r["pick_obj_ok"] for r in rs])),
                     "pick_obj_acc_multi": float(np.mean([r["pick_obj_ok"] for r in multi])) if multi else None, "n_multi": len(multi),
                     "goal_err_cm_median": float(100 * np.median([r["goal_err_m"] for r in rs])),
                     "goal_within_2cm": float(np.mean([r["goal_err_m"] < 0.02 for r in rs])),
                     "both_ok": float(np.mean([r["pick_patch_ok"] and r["goal_err_m"] < 0.02 for r in rs])),
                     "both_obj_ok": float(np.mean([r["pick_obj_ok"] and r["goal_err_m"] < 0.02 for r in rs]))}
                if "demo_ptr_ok" in rs[0]:
                    m["demo_ptr_acc"] = float(np.mean([r["demo_ptr_ok"] for r in rs]))
                return m
            res = {"all": summ(rows), "seen": summ([r for r in rows if not r["held_out"]]), "held_out": summ([r for r in rows if r["held_out"]])}
            if swaps and not ds.augment:
                res["swap"] = swap_tests(model, ds, dev)
            return res, rows
        finally:
            model.train(was_training)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("train_dir"); ap.add_argument("val_dir"); ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=20000); ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--device", default="cuda", choices=["cpu", "cuda"])
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--action-head", default="pointer", choices=["pointer", "regression", "flow"])
    ap.add_argument("--flow-steps", type=int, default=10)
    ap.add_argument("--flow-noise", default="random", choices=["zero", "random"],
                    help="flow inference start: deterministic zero or a standard Gaussian draw")
    ap.add_argument("--lr", type=float, default=3e-4); ap.add_argument("--max-pairs", type=int, default=None)
    ap.add_argument("--eval-seed", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--cams", default="overhead,wrist_left,wrist_right")
    ap.add_argument("--eval-every", type=int, default=1000); ap.add_argument("--d", type=int, default=256)
    ap.add_argument("--n-cross", type=int, default=4); ap.add_argument("--n-spatial", type=int, default=2)
    ap.add_argument("--fixed-pairs", action="store_true", help="no demo re-pairing, no demo scenes as queries, no label augmentation (ablation)")
    ap.add_argument("--pick-head", default="linear", choices=["linear", "bilinear"])
    ap.add_argument("--tokens-dir", default="tokens", help="token cache folder inside each dataset dir")
    ap.add_argument("--diff-tokens", action="store_true", help="add demo change tokens (end - start) as a third demo frame")
    ap.add_argument("--no-augment", action="store_true", help="re-pairing only, without (cylinder, relation) label augmentation (ablation)")
    ap.add_argument("--rgb", action="store_true", help="append the mean colour of each token cell (needs icl.cache_rgb)")
    ap.add_argument("--demo-pointer", action="store_true", help="auxiliary pointers to the demonstrated object; pick matches its appearance")
    ap.add_argument("--ptr-weight", type=float, default=1.0, help="weight of the demo pointer loss")
    a = ap.parse_args()
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    dev = a.device
    cams = a.cams.split(",")
    tr = PairDataset(a.train_dir, split="seen", cams=cams, max_pairs=a.max_pairs, repair=not a.fixed_pairs, demo_scenes=not a.fixed_pairs,
                     augment=not (a.fixed_pairs or a.no_augment), tokens_dir=a.tokens_dir, rgb=a.rgb)
    va = PairDataset(a.val_dir, split="all", cams=cams, tokens_dir=a.tokens_dir, rgb=a.rgb)
    grids = {c: tr.meta["cams"][c]["grid"] for c in cams}
    model = build_model(vars(a), grids, in_dim=tr.meta["dim"]).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.05)   # fp32 master weights; bf16 autocast
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.steps, pct_start=0.05)
    torch.random.default_generator.manual_seed(a.seed)
    dl = torch.utils.data.DataLoader(tr, batch_size=a.batch, shuffle=True, collate_fn=collate, num_workers=a.workers, drop_last=True, persistent_workers=a.workers > 0)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps({**vars(a), "n_train": len(tr), "n_val": len(va), "params": sum(p.numel() for p in model.parameters())}, indent=1))
    print(f"train scenes {len(tr)} from {len(tr.idx)} pairs (seen combos only, re-pairing {'off' if a.fixed_pairs else 'on'}, augmentation {'off' if a.fixed_pairs or a.no_augment else 'on'}), val pairs {len(va)}, params {sum(p.numel() for p in model.parameters()) / 1e6:.2f} M", flush=True)
    if not len(dl):
        raise ValueError("Training dataset is smaller than --batch; reduce the batch size.")
    step, t0, log = 0, time.perf_counter(), []
    best = -1.0
    while step < a.steps:
        for b in dl:
            tokens = {c: t.to(dev, non_blocking=True) for c, t in b["tokens"].items()}
            tgt = {k: b[k].to(dev) for k in ("pick_idx", "goal_idx", "pick_off", "goal_off", "demo_start_idx", "demo_end_idx")}
            with torch.autocast(a.device, dtype=torch.bfloat16, enabled=a.device == "cuda"):
                if a.action_head == "pointer":
                    o = model(tokens)
                else:
                    o = model(tokens, action_target=action_targets(tgt, grids["overhead"]))
            loss, parts = loss_fn({k: v.float() for k, v in o.items()}, tgt, ptr_weight=a.ptr_weight)
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); step += 1
            if step % 100 == 0:
                print(f"step {step} loss {loss.item():.3f} {parts} {time.perf_counter() - t0:.0f}s", flush=True)
            if step % a.eval_every == 0 or step == a.steps:
                m, _ = evaluate(model, va, dev, eval_seed=a.eval_seed)
                log.append({"step": step, **m}); (out / "log.json").write_text(json.dumps(log, indent=1))
                print(f"  eval@{step}: all {m['all']} | held_out {m['held_out']} | swap {m.get('swap')}", flush=True)
                if m["all"]["both_obj_ok"] >= best:   # per-object pick, as executed in the simulator
                    best = m["all"]["both_obj_ok"]; torch.save({"model": model.state_dict(), "config": vars(a), "grids": grids, "step": step}, out / "best.pt")
                torch.save({"model": model.state_dict(), "config": vars(a), "grids": grids, "step": step}, out / "last.pt")
            if step >= a.steps:
                break


if __name__ == "__main__":
    main()
