"""Controller evaluation: success rate of the scripted pick-and-place, by scene complexity.

    uv run python -m robofab.eval_controller --episodes 200 --distractors 0 1 3 --workers 16 --out runs/controller_eval.json

Every episode samples a fresh scene (seeded, so results are reproducible), runs the full physics
pick-and-place, and is judged by `tasks.judge`. Relations are balanced across episodes.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from .tasks import RELATIONS, sample_relational_scene

_ENV = None


def _init() -> None:
    global _ENV
    from .rollout import Env
    _ENV = Env()


def _run(job: tuple[int, int, str]) -> dict:
    seed, n_dist, relation = job
    scene = sample_relational_scene(np.random.default_rng(seed), n_dist, relation)
    t = time.time()
    result = _ENV.run(scene)
    result.update(seed=seed, wall_time=time.time() - t)
    return result


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval for a binomial proportion."""
    if n == 0:
        return 0.0, 0.0
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return float(centre - half), float(centre + half)


def summarize(results: list[dict]) -> dict:
    out = {}
    for n_dist in sorted({r["n_distractors"] for r in results}):
        rs = [r for r in results if r["n_distractors"] == n_dist]
        k = sum(r["success"] for r in rs)
        lo, hi = wilson(k, len(rs))
        fails = Counter(r["reason"] for r in rs if not r["success"])
        errs = [r["pos_err"] for r in rs if r["success"]]
        out[str(n_dist)] = {
            "episodes": len(rs), "successes": k, "success_rate": k / len(rs), "ci95": [lo, hi],
            "failures": dict(fails), "median_pos_err_cm": float(np.median(errs) * 100) if errs else None,
            "p95_pos_err_cm": float(np.percentile(errs, 95) * 100) if errs else None,
            "by_relation": {rel: [sum(r["success"] for r in rs if r["relation"] == rel),
                                  sum(1 for r in rs if r["relation"] == rel)] for rel in RELATIONS},
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=200, help="episodes per distractor count")
    ap.add_argument("--distractors", type=int, nargs="+", default=[0, 1, 3])
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="runs/controller_eval.json")
    args = ap.parse_args()

    rels = list(RELATIONS)
    jobs = [(args.seed + 100_000 * nd + i, nd, rels[i % len(rels)]) for nd in args.distractors for i in range(args.episodes)]
    t0 = time.time()
    with ProcessPoolExecutor(args.workers, mp_context=mp.get_context("spawn"), initializer=_init) as pool:
        results = list(pool.map(_run, jobs, chunksize=4))
    wall = time.time() - t0

    summary = summarize(results)
    print(f"{len(results)} episodes in {wall:.0f}s on {args.workers} workers\n")
    print("| Scene | Episodes | Success (%) | 95% CI | Median / p95 error (cm) | Failures |")
    print("|---|---|---|---|---|---|")
    for nd, s in summary.items():
        fails = ", ".join(f"{k} {v}" for k, v in sorted(s["failures"].items(), key=lambda kv: -kv[1])) or "none"
        print(f"| {nd} distractors | {s['episodes']} | {100 * s['success_rate']:.1f} | "
              f"[{100 * s['ci95'][0]:.1f}, {100 * s['ci95'][1]:.1f}] | "
              f"{s['median_pos_err_cm']:.1f} / {s['p95_pos_err_cm']:.1f} | {fails} |")
    print("\nSuccess by relation (successes/episodes):")
    for nd, s in summary.items():
        print(f"  {nd} distractors: " + ", ".join(f"{rel} {a}/{b}" for rel, (a, b) in s["by_relation"].items()))

    with open(args.out, "w") as f:
        json.dump({"args": vars(args), "wall_time_s": wall, "summary": summary, "episodes": results}, f)
    print(f"\nsaved {args.out}")


if __name__ == "__main__":
    main()
