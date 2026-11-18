"""Query-side fine-tuning of the encoder for the relational model: the comparison of a frozen with a query-side
fine-tuned encoder that the literature review recommends (query side fine-tuned, demonstration side frozen and
cached, as in ContextFlow).

Everything is as in icl.train (data, re-pairing, label augmentation, model, losses, optimiser, one-cycle schedule,
steps, validation every `eval_every` steps with the swap tests, best.pt by the validation queries with the right
object and the goal within 2 cm), except that the query frame of the external (overhead) camera is not read from
the token cache but encoded live by the encoder of the cache (DINOv2 ViT-S/14 with registers, 448 px, patch tokens
pooled 2x2 to 16x16). Its first 12 - `ft_blocks` blocks stay frozen; its last `ft_blocks` blocks and the final norm
are trained with the learning rate `enc_lr`. The demonstration frames and the wrist cameras keep their cached,
frozen tokens.

For validation and test, the query frames of the split (the execution start frames; no frame of an evaluation
split is both a demonstration and a query) are encoded once by the current encoder and replace the cached query
tokens of the overhead camera, and icl.train.evaluate scores the model as it scores the frozen one. At the start the
live tokens of the initial encoder are compared with the cache (cosine), which checks that the preprocessing is the
cache's. After training best.pt is evaluated on --test-dir: <out>/eval_test.json and <out>/eval_test_rows.json, as
icl.train_heads writes them.

python -m icl.train_qft <train_dir> <val_dir> --out runs/<name> [--ft-blocks 4] [--enc-lr 3e-5] [--steps 8000]
    [--seed 0] [--demo-pointer] [--tokens-dir tokens_pool2] [--test-dir ../data/rel_test]
"""
import argparse, json, time
from pathlib import Path

import numpy as np
import timm
import torch
import torch.nn.functional as F
from PIL import Image

from .data import PairDataset
from .encode import ENCODER
from .model import build_model, loss_fn
from .train import collate, evaluate


class QueryImagePairs(PairDataset):
    """PairDataset that also returns the overhead image of the query frame as uint8 (H, W, 3)."""

    def __getitem__(self, i):
        out = super().__getitem__(i)
        k, half = self.scenes[i][0], self.scenes[i][1]
        out["qimg"] = torch.from_numpy(np.asarray(Image.open(self.root / self.pairs[k][half]["frames"]["start"]["overhead"]).convert("RGB")).copy())
        return out


class QueryEncoder(torch.nn.Module):
    """The cache's encoder for the overhead camera, with its last `ft_blocks` blocks and final norm trainable."""

    def __init__(self, ft_blocks: int = 4, pool: int = 2, px: int = 448):
        super().__init__()
        self.m = timm.create_model(ENCODER, pretrained=True, num_classes=0, img_size=px)
        cfg = timm.data.resolve_data_config({}, model=self.m)
        self.register_buffer("mean", torch.tensor(cfg["mean"]).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(cfg["std"]).view(1, 3, 1, 1), persistent=False)
        self.n_frozen = len(self.m.blocks) - ft_blocks
        self.grid, self.pool = px // 14, pool
        for p in self.m.parameters():
            p.requires_grad_(False)
        for blk in self.m.blocks[self.n_frozen:]:
            for p in blk.parameters():
                p.requires_grad_(True)
        for p in self.m.norm.parameters():
            p.requires_grad_(True)

    def trainable_state(self):
        return {k: v for k, v in self.m.state_dict().items() if k.startswith("norm.") or
                (k.startswith("blocks.") and int(k.split(".")[1]) >= self.n_frozen)}

    def forward(self, img):
        """img: (B, H, W, 3) uint8 -> (B, g*g, D) pooled patch tokens, as icl.encode.FrozenEncoder computes them."""
        m = self.m
        x = (img.permute(0, 3, 1, 2).float() / 255 - self.mean) / self.std
        with torch.no_grad():
            x = m.norm_pre(m.patch_drop(m._pos_embed(m.patch_embed(x))))
            for blk in m.blocks[:self.n_frozen]:
                x = blk(x)
        for blk in m.blocks[self.n_frozen:]:
            x = blk(x)
        x = m.norm(x)
        B, g = len(img), self.grid // self.pool
        p = x[:, m.num_prefix_tokens:].reshape(B, self.grid, self.grid, -1).permute(0, 3, 1, 2)
        return F.avg_pool2d(p.float(), self.pool).permute(0, 2, 3, 1).reshape(B, g * g, -1)


def with_query(tokens: dict, q: torch.Tensor, qi: int = 2) -> dict:
    """The tokens with the overhead tokens of frame `qi` (the query) replaced by `q`."""
    t = dict(tokens); ov = t["overhead"]
    t["overhead"] = torch.cat([ov[:, :qi], q[:, None].to(ov.dtype), ov[:, qi + 1:]], 1)
    return t


@torch.no_grad()
def query_tokens(enc: QueryEncoder, ds: PairDataset, dev: str, batch: int = 32) -> dict:
    """Live overhead tokens of the execution start frame of every pair of an evaluation split: {pair: (T, D)}."""
    was = enc.training; enc.eval(); out = {}
    ks = [int(k) for k in ds.idx]
    for b0 in range(0, len(ks), batch):
        kb = ks[b0:b0 + batch]
        ims = np.stack([np.asarray(Image.open(ds.root / ds.pairs[k]["execution"]["frames"]["start"]["overhead"]).convert("RGB")) for k in kb])
        with torch.autocast(dev, dtype=torch.bfloat16, enabled=dev == "cuda"):
            q = enc(torch.from_numpy(ims).to(dev))
        for k, t in zip(kb, q.float().cpu().numpy()):
            out[k] = t
    enc.train(was)
    return out


def patched(ds: PairDataset, live: dict) -> PairDataset:
    """The evaluation split with its query tokens of the overhead camera replaced by the live ones (in memory)."""
    qi = ds.frame_of["execution"]
    if not hasattr(ds, "_frozen_overhead"):
        ds._frozen_overhead = ds.patch["overhead"]
    arr = np.array(ds._frozen_overhead)                     # a copy of the cached tokens (float16)
    for k, t in live.items():
        arr[k, qi] = t.astype(arr.dtype)
    ds.patch["overhead"] = arr
    return ds


def cache_cosine(ds: PairDataset, live: dict) -> tuple[float, float]:
    qi = ds.frame_of["execution"]; src = getattr(ds, "_frozen_overhead", ds.patch["overhead"])
    cs = []
    for k, t in live.items():
        c = np.asarray(src[k, qi], np.float32)
        cs.append(float(np.mean(np.sum(c * t, -1) / (np.linalg.norm(c, axis=-1) * np.linalg.norm(t, axis=-1) + 1e-9))))
    return float(np.mean(cs)), float(np.min(cs))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("train_dir"); ap.add_argument("val_dir"); ap.add_argument("--out", required=True)
    ap.add_argument("--ft-blocks", type=int, default=4, help="trained blocks at the end of the encoder (of 12), with its final norm")
    ap.add_argument("--enc-lr", type=float, default=3e-5, help="peak learning rate of the encoder's trained blocks")
    ap.add_argument("--steps", type=int, default=8000); ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4); ap.add_argument("--max-pairs", type=int, default=None)
    ap.add_argument("--val-max-pairs", type=int, default=None, help="for smoke tests only")
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--cams", default="overhead,wrist_left,wrist_right")
    ap.add_argument("--eval-every", type=int, default=1000); ap.add_argument("--d", type=int, default=256)
    ap.add_argument("--n-cross", type=int, default=4); ap.add_argument("--n-spatial", type=int, default=2)
    ap.add_argument("--tokens-dir", default="tokens_pool2", help="token cache folder inside each dataset dir")
    ap.add_argument("--demo-pointer", action="store_true", help="auxiliary pointers to the demonstrated object; pick matches its appearance")
    ap.add_argument("--ptr-weight", type=float, default=1.0, help="weight of the demo pointer loss")
    ap.add_argument("--test-dir", default=None, help="evaluate best.pt on this split after training")
    ap.add_argument("--device", default="cuda", help="cpu for smoke tests only")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    dev = a.device
    cams = a.cams.split(",")
    assert "overhead" in cams
    tr = QueryImagePairs(a.train_dir, split="seen", cams=cams, max_pairs=a.max_pairs, repair=True, demo_scenes=True, augment=True, tokens_dir=a.tokens_dir)
    va = PairDataset(a.val_dir, split="all", cams=cams, max_pairs=a.val_max_pairs, tokens_dir=a.tokens_dir)
    grids = {c: tr.meta["cams"][c]["grid"] for c in cams}
    assert grids["overhead"] == 16 and tr.meta["encoder"] == ENCODER, "the live encoder reproduces the 16x16 cache of icl.encode"
    cfg = {**vars(a), "model": "query_ft", "fixed_pairs": False, "pick_head": "linear", "diff_tokens": False, "no_augment": False, "rgb": False}
    model = build_model(cfg, grids, in_dim=tr.meta["dim"]).to(dev)
    enc = QueryEncoder(ft_blocks=a.ft_blocks).to(dev)
    enc_par = [p for p in enc.parameters() if p.requires_grad]
    opt = torch.optim.AdamW([{"params": model.parameters(), "lr": a.lr}, {"params": enc_par, "lr": a.enc_lr}], weight_decay=0.05)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[a.lr, a.enc_lr], total_steps=a.steps, pct_start=0.05)
    dl = torch.utils.data.DataLoader(tr, batch_size=a.batch, shuffle=True, collate_fn=collate, num_workers=a.workers, drop_last=True,
                                     persistent_workers=a.workers > 0)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    live = query_tokens(enc, va, dev)
    cos_mean, cos_min = cache_cosine(va, live)
    n_par, n_enc = sum(p.numel() for p in model.parameters()), sum(p.numel() for p in enc_par)
    (out / "config.json").write_text(json.dumps({**cfg, "n_train": len(tr), "n_val": len(va), "params": n_par, "enc_trained_params": n_enc,
                                                 "init_cache_cosine": {"mean": cos_mean, "min": cos_min}}, indent=1))
    print(f"train scenes {len(tr)} from {len(tr.idx)} pairs, val pairs {len(va)}, params {n_par / 1e6:.2f} M + encoder {n_enc / 1e6:.2f} M trained "
          f"(last {a.ft_blocks} blocks); live query tokens of the initial encoder against the cache: cosine mean {cos_mean:.4f}, min {cos_min:.4f}", flush=True)
    step, t0, log, best = 0, time.perf_counter(), [], -1.0

    def save(path, step):
        torch.save({"model": model.state_dict(), "enc": enc.trainable_state(), "config": cfg, "grids": grids, "step": step}, path)

    while step < a.steps:
        for b in dl:
            tokens = {c: t.to(dev, non_blocking=True) for c, t in b["tokens"].items()}
            tgt = {k: b[k].to(dev) for k in ("pick_idx", "goal_idx", "pick_off", "goal_off", "demo_start_idx", "demo_end_idx")}
            with torch.autocast(dev, dtype=torch.bfloat16, enabled=dev == "cuda"):
                q = enc(b["qimg"].to(dev, non_blocking=True))
                o = model(with_query(tokens, q))
            loss, parts = loss_fn({k: v.float() for k, v in o.items()}, tgt, ptr_weight=a.ptr_weight)
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(list(model.parameters()) + enc_par, 1.0)
            opt.step(); sched.step(); step += 1
            if step % 100 == 0:
                print(f"step {step} loss {loss.item():.3f} {parts} {time.perf_counter() - t0:.0f}s", flush=True)
            if step % a.eval_every == 0 or step == a.steps:
                live = query_tokens(enc, va, dev)
                cos_mean, cos_min = cache_cosine(va, live)
                m, _ = evaluate(model, patched(va, live), dev)
                log.append({"step": step, **m, "cache_cosine": cos_mean}); (out / "log.json").write_text(json.dumps(log, indent=1))
                print(f"  eval@{step}: all {m['all']} | held_out {m['held_out']} | swap {m.get('swap')} | query tokens against the cache: cosine {cos_mean:.4f}", flush=True)
                if m["all"]["both_obj_ok"] >= best:   # per-object pick, as executed in the simulator
                    best = m["all"]["both_obj_ok"]; save(out / "best.pt", step)
                save(out / "last.pt", step)
            if step >= a.steps:
                break
    if a.test_dir:
        ck = torch.load(out / "best.pt", map_location=dev, weights_only=False)
        model.load_state_dict(ck["model"]); enc.m.load_state_dict(ck["enc"], strict=False)
        te = PairDataset(a.test_dir, split="all", cams=cams, tokens_dir=a.tokens_dir)
        live = query_tokens(enc, te, dev)
        cos_mean, _ = cache_cosine(te, live)
        m, rows = evaluate(model, patched(te, live), dev)
        (out / "eval_test.json").write_text(json.dumps({"checkpoint": str(out / "best.pt"), "step": ck["step"], "data": str(a.test_dir), "cache_cosine": cos_mean, **m}, indent=1))
        (out / "eval_test_rows.json").write_text(json.dumps({"checkpoint": str(out / "best.pt"), "step": ck["step"], "data": str(a.test_dir),
                                                             "tokens_dir": a.tokens_dir, "all": m["all"], "rows": rows}))
        print(json.dumps({"test": True, "step": ck["step"], "cache_cosine": cos_mean, "all": m["all"], "held_out": m["held_out"], "swap": m.get("swap")}), flush=True)


if __name__ == "__main__":
    main()
