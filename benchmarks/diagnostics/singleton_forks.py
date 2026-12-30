"""Replay the first disagreement between a scalar continuation and its parent against H0."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import json
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch

from benchmarks.arena.teacher_arena import ArenaEngine
from benchmarks.diagnostics.first_choice import first_choice
from benchmarks.training.actor_critic_pilot import greedy
from benchmarks.training.singleton_pilot import SingletonPolicy
from guai_zero.game import GamePlay
from guai_zero.game.hand_code import rank_counts, subtract
from guai_zero.network import load_checkpoint


def describe(obs, old, new):
    def breaks_pair(cards):
        before = rank_counts(obs.hand)[:-2]
        after = rank_counts(subtract(obs.hand, cards))[:-2]
        return any(a == 2 and b == 1 for a, b in zip(before, after))

    sizes = [[n for i, n in enumerate(obs.sizes) if n and i != obs.player and (i-obs.player) % 2 == parity]
             for parity in (0, 1)]
    return dict(own=obs.sizes[obs.player], teammate=min(sizes[0]), opponent=min(sizes[1]),
                old_split=breaks_pair(old), new_split=breaks_pair(new),
                change="pass_to_play" if not old else "play_to_pass" if not new else "play_to_play")


def setup(models):
    global policies
    torch.set_num_threads(1)
    policies = {}
    for seed, (path, initial, final) in models.items():
        net = load_checkpoint(path)
        policies[seed] = [greedy(SingletonPolicy(net, w)) for w in (initial, final)]


def replay(job):
    deal, seed, side = job
    env = GamePlay()
    env.engine = ArenaEngine()
    env.reset(deal, deal % 6)
    row = first_choice(env, *policies[seed], side)
    if row["context"] != "same":
        if not row["before_head"] or row["context"] != "opponent":
            raise ValueError("Unexpected divergence outside pre-head responses")
        row.update(describe(env.observe(), bytes.fromhex(row["old"]), bytes.fromhex(row["new"])))
    env.engine.moves.cache_clear()
    return dict(deal=deal, seed=seed, side=side, **row)


def summarize(rows):
    def metric(group):
        if not group:
            return dict(n=0)
        deals, idx = np.unique([r["deal"] for r in group], return_inverse=True)
        draws = np.random.default_rng(907).integers(len(deals), size=(10000, len(deals)))
        denominators = np.bincount(idx)[draws].sum(1)
        result = dict(n=len(group), deals=len(deals))
        for key, branch in (("first", "ba"), ("whole", "bb")):
            delta = [r["outcomes"][branch]["margin"] - r["outcomes"]["aa"]["margin"] for r in group]
            totals = np.bincount(idx, weights=delta)
            ci = np.percentile(totals[draws].sum(1) / denominators, [2.5, 97.5])
            result[key] = [round(float(x), 4) for x in (np.mean(delta), *ci)]
        return result

    forks = [r for r in rows if r["context"] != "same"]
    report = dict(all=metric(rows), changed=metric(forks), same=len(rows)-len(forks))
    for change in ("pass_to_play", "play_to_pass", "play_to_play"):
        report[change] = metric([r for r in forks if r["change"] == change])
    for key in ("old_split", "new_split", "teammate", "opponent"):
        for flag in (True, False):
            report[f"{key}/{flag}"] = metric([r for r in forks if
                (r[key] if key.endswith("_split") else r[key] <= 10) == flag])
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--start", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    deals = range(args.start, args.start+192)
    models = {}
    for group in ("main", "confirm"):
        run = json.loads((args.source / f"single-{group}/metrics.json").read_text())
        used = set(run["prior_deals"])
        used.update(g["deal"] for log in run["training"].values() for b in log for g in b["games"])
        used.update(d for s in run["eval_starts"] for d in range(s, s+48))
        if used.intersection(deals) or run.get("learn_pass") or run.get("weight_order"):
            parser.error("Use fresh deals and scalar continuations")
        for s, w in run["weights"].items():
            models[s] = (Path(run["parent"]) / f"actor-{s}.pt", run["initial"][s], w)
    args.out.mkdir(parents=True, exist_ok=False)
    with ProcessPoolExecutor(args.workers, mp_context=get_context("spawn"), initializer=setup,
                             initargs=(models,)) as pool:
        rows = list(pool.map(replay, product(deals, models, (0, 1))))
    (args.out / "games.json").write_text(json.dumps(rows) + "\n")
    report = summarize(rows)
    (args.out / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report)


if __name__ == "__main__":
    main()
