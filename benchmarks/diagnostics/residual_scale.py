"""Probe frozen section 91 readouts against H0 on shared training deals only."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch

from benchmarks.arena.h1_pool import load_runs
from benchmarks.arena.teacher_arena import ArenaEngine, rule_choice
from benchmarks.training.actor_critic_pilot import greedy
from benchmarks.training.singleton_pilot import SingletonPolicy
from guai_zero.game import GamePlay
from guai_zero.network import load_checkpoint

ARMS = ("paired", "control")
SCALES = (0.1, 0.25, 0.5, 1, -0.25)


def sample_deals(root, groups, starts):
    rng = np.random.default_rng(92)
    excluded = {d for start in starts for d in range(start, start + 48)}
    deals = {}
    for group, seeds in groups.items():
        logs = [json.loads((root / f"{arm}-{group}/metrics.json").read_text())["training"]
                for arm in ARMS]
        for i in range(8):
            shared = set.intersection(*[{g["deal"] for g in log[s][i]["games"]}
                                        for log in logs for s in seeds])
            if len(shared) != 32 or shared & excluded:
                raise ValueError("Expected 32 shared training deals per batch, disjoint from evaluation")
            excluded.update(shared)
            for deal in rng.choice(sorted(shared), size=4, replace=False):
                deals[int(deal)] = seeds
    return deals


def setup(models):
    global policies
    torch.set_num_threads(1)
    policies = {}
    for seed, (path, weights) in models.items():
        model = load_checkpoint(path)
        base = weights["parent"]
        team = {"0": greedy(SingletonPolicy(model, base))}
        for arm in ARMS:
            w = torch.tensor(weights[arm]["residual"])
            for scale in SCALES:
                team[f"{arm}/{scale}"] = greedy(SingletonPolicy(model, base, residual=w * scale))
        policies[seed] = team


def replay(job):
    deal, seeds = job
    env = GamePlay()
    env.engine = ArenaEngine()
    rows = []
    for seed in seeds:
        team = policies[seed]
        for side in (0, 1):
            changes = Counter()
            margins = {}
            for key, actor in team.items():
                def select(obs, moves):
                    if len(moves) == 1:
                        return moves[0]
                    if obs.player % 2 != side:
                        return rule_choice(obs, moves)
                    chosen = actor(obs, moves)
                    if key == "0":
                        # Compare all choices on one reference trajectory, even after divergence.
                        changes["decisions"] += 1
                        for name, other in team.items():
                            if name != "0":
                                changes[name] += int(other(obs, moves) != chosen)
                    return chosen

                scores = env.run_episode(select, deal, deal % 6)
                margins[key] = scores[side] - scores[1 - side]
            rows.append(dict(seed=seed, side=side, margins=margins, changes=changes))
    env.engine.moves.cache_clear()
    return dict(deal=deal, rows=rows)


def summarize(batches):
    # Combine sides and seeds within each deal before resampling.
    rng = np.random.default_rng(907)
    draws = rng.integers(len(batches), size=(10000, len(batches)))

    def estimate(x):
        lo, hi = np.percentile(x[draws].mean(1), (2.5, 97.5))
        return [round(float(v), 4) for v in (x.mean(), lo, hi)]

    counts = Counter()
    for batch in batches:
        for row in batch["rows"]:
            counts.update(row["changes"])
    scores = {k: np.array([np.mean([r["margins"][k] for r in b["rows"]]) for b in batches])
              for k in batches[0]["rows"][0]["margins"]}
    results = {k: dict(mean=round(float(v.mean()), 4), gain=estimate(v - scores["0"]), changes=counts[k])
               for k, v in scores.items()}
    direction = {a: estimate(scores[f"{a}/0.25"] - scores[f"{a}/-0.25"]) for a in ARMS}
    return dict(deals=len(batches), decisions=counts["decisions"], results=results, direction=direction)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    models, groups, _, starts = load_runs(args.root, "paired")
    deals = sample_deals(args.root, groups, starts)
    args.out.mkdir(parents=True, exist_ok=False)
    with ProcessPoolExecutor(args.workers, mp_context=get_context("spawn"), initializer=setup,
                             initargs=(models,)) as pool:
        batches = list(pool.map(replay, deals.items()))
    (args.out / "games.json").write_text(json.dumps(batches) + "\n")
    report = dict(source=str(args.root), groups=groups, combined=summarize(batches))
    for group, seeds in groups.items():
        report[group] = summarize([b for b in batches if b["rows"][0]["seed"] in seeds])
    (args.out / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report["combined"])


if __name__ == "__main__":
    main()
