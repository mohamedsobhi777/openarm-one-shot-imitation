"""Train the relational model with an action head (icl.action_heads: flow matching or regression) in place of the
pointer heads, with everything else as in icl.train: the same data, re-pairing and augmentation, trunk, auxiliary
demonstration pointer, optimiser, schedule, number of steps, validation every `eval_every` steps (icl.train.evaluate,
with the swap tests) and choice of best.pt by the validation episodes with the right object and the goal within 2 cm.
After training, best.pt is evaluated on --test-dir: <out>/eval_test.json (as icl.eval_ckpt writes it) and
<out>/eval_test_rows.json (as icl.eval_rel_rows writes it).

python -m icl.train_heads <train_dir> <val_dir> --out runs/<name> --head flow|regress [--steps 8000] [--seed 0]
    [--demo-pointer] [--tokens-dir tokens_pool2] [--test-dir ../data/rel_test] [--n-dec 2] [--flow-steps 10]
"""
import argparse, json, time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .action_heads import build_action_model
from .camera import CAM
from .data import PairDataset
from .train import collate, evaluate


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("train_dir"); ap.add_argument("val_dir"); ap.add_argument("--out", required=True)
    ap.add_argument("--head", required=True, choices=["flow", "regress"])
    ap.add_argument("--n-dec", type=int, default=2, help="cross-attention blocks of the action token")
    ap.add_argument("--flow-steps", type=int, default=10, help="Euler steps of the flow at evaluation")
    ap.add_argument("--steps", type=int, default=8000); ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4); ap.add_argument("--max-pairs", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--cams", default="overhead,wrist_left,wrist_right")
    ap.add_argument("--eval-every", type=int, default=1000); ap.add_argument("--d", type=int, default=256)
    ap.add_argument("--n-cross", type=int, default=4); ap.add_argument("--n-spatial", type=int, default=2)
    ap.add_argument("--tokens-dir", default="tokens_pool2", help="token cache folder inside each dataset dir")
    ap.add_argument("--demo-pointer", action="store_true", help="auxiliary pointers to the demonstrated object; the head reads its appearance match")
    ap.add_argument("--ptr-weight", type=float, default=1.0, help="weight of the demo pointer loss")
    ap.add_argument("--test-dir", default=None, help="evaluate best.pt on this split after training")
    a = ap.parse_args()
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    dev = "cuda"
    cams = a.cams.split(",")
    tr = PairDataset(a.train_dir, split="seen", cams=cams, max_pairs=a.max_pairs, repair=True, demo_scenes=True, augment=True, tokens_dir=a.tokens_dir)
    va = PairDataset(a.val_dir, split="all", cams=cams, tokens_dir=a.tokens_dir)
    grids = {c: tr.meta["cams"][c]["grid"] for c in cams}
    cfg = {**vars(a), "model": "action_heads"}
    model = build_action_model(cfg, grids, in_dim=tr.meta["dim"]).to(dev)
    n_par = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.05)   # fp32 master weights; bf16 autocast
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.steps, pct_start=0.05)
    dl = torch.utils.data.DataLoader(tr, batch_size=a.batch, shuffle=True, collate_fn=collate, num_workers=4, drop_last=True, persistent_workers=True)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps({**cfg, "n_train": len(tr), "n_val": len(va), "params": n_par}, indent=1))
    print(f"head {a.head}: train scenes {len(tr)} from {len(tr.idx)} pairs, val pairs {len(va)}, params {n_par / 1e6:.2f} M", flush=True)
    step, t0, log, best = 0, time.perf_counter(), [], -1.0
    while step < a.steps:
        for b in dl:
            tokens = {c: t.to(dev, non_blocking=True) for c, t in b["tokens"].items()}
            target = (torch.cat([b["pick_px"], b["goal_px"]], -1) / CAM.res * 2 - 1).to(dev)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                o = model(tokens, target=target)
            loss = o["act_loss"].float(); parts = {"act": loss.item()}
            if a.demo_pointer:
                l_ptr = 0.5 * (F.cross_entropy(o["dptr_start_logits"].float(), b["demo_start_idx"].to(dev))
                               + F.cross_entropy(o["dptr_end_logits"].float(), b["demo_end_idx"].to(dev)))
                loss = loss + a.ptr_weight * l_ptr; parts["demo_ptr"] = l_ptr.item()
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); step += 1
            if step % 100 == 0:
                print(f"step {step} loss {loss.item():.3f} {parts} {time.perf_counter() - t0:.0f}s", flush=True)
            if step % a.eval_every == 0 or step == a.steps:
                m, _ = evaluate(model, va, dev)
                log.append({"step": step, **m}); (out / "log.json").write_text(json.dumps(log, indent=1))
                print(f"  eval@{step}: all {m['all']} | held_out {m['held_out']} | swap {m.get('swap')}", flush=True)
                ck = {"model": model.state_dict(), "config": cfg, "grids": grids, "step": step}
                if m["all"]["both_obj_ok"] >= best:   # per-object pick, as executed in the simulator
                    best = m["all"]["both_obj_ok"]; torch.save(ck, out / "best.pt")
                torch.save(ck, out / "last.pt")
            if step >= a.steps:
                break
    if a.test_dir:
        ck = torch.load(out / "best.pt", map_location=dev, weights_only=False)
        model.load_state_dict(ck["model"])
        te = PairDataset(a.test_dir, split="all", cams=cams, tokens_dir=a.tokens_dir)
        m, rows = evaluate(model, te, dev)
        (out / "eval_test.json").write_text(json.dumps({"checkpoint": str(out / "best.pt"), "step": ck["step"], "data": str(a.test_dir), **m}, indent=1))
        (out / "eval_test_rows.json").write_text(json.dumps({"checkpoint": str(out / "best.pt"), "step": ck["step"], "data": str(a.test_dir),
                                                             "tokens_dir": a.tokens_dir, "all": m["all"], "rows": rows}))
        print(json.dumps({"test": True, "step": ck["step"], "all": m["all"], "held_out": m["held_out"], "swap": m.get("swap")}), flush=True)


if __name__ == "__main__":
    main()
