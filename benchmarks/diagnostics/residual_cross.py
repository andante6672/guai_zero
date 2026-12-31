"""Cross-check the first residual Adam step on disjoint section 91 training deals."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch

from benchmarks.arena.h1_pool import load_runs
from benchmarks.arena.teacher_arena import ArenaEngine, rule_choice
from benchmarks.training.actor_critic_pilot import greedy
from benchmarks.training.parameter_pilot import PAIRS, SIGMA, STEP, loss_gradient, play
from benchmarks.training.singleton_pilot import SingletonPolicy, training_opponent
from guai_zero.game import GamePlay
from guai_zero.network import NetEvaluator, load_checkpoint

FRACTION = 0.25


def split_games(paired, control, start, slots):
    # Paired contains A+, A-. Control contains the same A+ followed by B-.
    if len(paired) != 2 * PAIRS or len(control) != 2 * PAIRS or paired[::2] != control[::2]:
        raise ValueError("Expected matching first-batch positive games")
    for i, slot in enumerate(slots):
        for game, deal in ((paired[2*i], start+i), (paired[2*i+1], start+i),
                           (control[2*i+1], start+PAIRS+i)):
            if (game["deal"] != deal or game["team"] != slot % 2
                    or game["opponent"] != training_opponent(slot, False)):
                raise ValueError("Unexpected deal, team or opponent in first batch")
    return paired[::2], paired[1::2], control[1::2]


def first_step(noise, positive, negative):
    scores = torch.tensor([[p["reward"], n["reward"]] for p, n in zip(positive, negative)],
                          dtype=torch.float32)
    gradient = loss_gradient(noise, scores).flatten()
    w = torch.nn.Parameter(torch.zeros_like(gradient))
    opt = torch.optim.Adam([w], lr=STEP)
    w.grad = gradient
    opt.step()
    return dict(gradient=gradient.tolist(), step=w.tolist())


def setup(models, history):
    global players
    torch.set_num_threads(1)
    players = {}
    old = greedy(NetEvaluator(load_checkpoint(history)))
    for seed, (path, weights) in models.items():
        model = load_checkpoint(path)
        base = weights["parent"]
        rivals = dict(rule=rule_choice, history=old, parent=greedy(SingletonPolicy(model, base)))
        players[seed] = model, base, rivals


def estimate(task):
    seed, start, paired, control = task
    model, base, rivals = players[seed]
    rng = np.random.default_rng([int(seed), 4])
    slots = rng.permutation(PAIRS)
    noise = torch.from_numpy(rng.standard_normal((model.hidden, PAIRS)).astype(np.float32).T.copy())
    noise = noise.unsqueeze(-1)
    ap, an, bn = split_games(paired["games"], control["games"], start, slots)
    a = first_step(noise, ap, an)
    for result, log in ((a, paired), (first_step(noise, ap, bn), control)):
        if result["gradient"] != log["gradient"] or result["step"] != log["weight"]:
            raise ValueError("First gradient or Adam step does not match the saved run")
    # Only B+ is missing. Both estimates start from the same zero readout.
    bp = []
    for z, game in zip(noise, bn):
        actor = SingletonPolicy(model, base, residual=SIGMA * z[:, 0])
        reward, choices = play(GamePlay(), actor, rivals[game["opponent"]], game["team"], game["deal"])
        bp.append(dict(game, reward=reward, decisions=len(choices)))
    b = first_step(noise, bp, bn)
    return dict(seed=seed, A=a, B=b, b_positive=bp)


def cross_jobs(result, paired):
    for source, targets in (("A", result["b_positive"]), ("B", paired["games"][::2])):
        for game in targets:
            yield result["seed"], source, result[source]["step"], game["deal"], game["opponent"]


def evaluate(job):
    seed, source, step, deal, opponent = job
    model, base, rivals = players[seed]
    delta = FRACTION * torch.tensor(step)
    policies = dict(zero=rivals["parent"], forward=greedy(SingletonPolicy(model, base, residual=delta)),
                    reverse=greedy(SingletonPolicy(model, base, residual=-delta)))
    matches = play_matches(deal, opponent, policies, rivals)
    return dict(seed=seed, source=source, deal=deal, opponent=opponent, matches=matches)


def play_matches(deal, opponent, policies, rivals):
    env = GamePlay()
    env.engine = ArenaEngine()
    # Reuse a scheduled H0 match in the fixed-H0 diagnostic.
    matches = {}
    for name in dict.fromkeys((opponent, "rule")):
        results = []
        for side in (0, 1):
            margins = {}
            for mode, actor in policies.items():
                def select(obs, moves):
                    if len(moves) == 1:
                        return moves[0]
                    return (actor if obs.player % 2 == side else rivals[name])(obs, moves)

                scores = env.run_episode(select, deal, deal % 6)
                margins[mode] = scores[side] - scores[1-side]
            results.append(margins)
        matches[name] = results
    env.engine.moves.cache_clear()
    return matches


def paired_scores(rows, fixed, modes):
    # Conditional intervals for these fitted updates, clustered by evaluation deal.
    by_deal = defaultdict(list)
    for row in rows:
        key = "rule" if fixed else row["opponent"]
        for game in row["matches"][key]:
            by_deal[row["deal"]].append([game[k] for k in modes])
    scores = np.array([np.mean(x, axis=0) for x in by_deal.values()]).T
    draws = np.random.default_rng(907).integers(len(by_deal), size=(10000, len(by_deal)))

    def interval(x):
        lo, hi = np.percentile(x[draws].mean(1), (2.5, 97.5))
        return [round(float(v), 4) for v in (x.mean(), lo, hi)]

    return scores, interval


def summarize(rows, fixed=False):
    (zero, forward, reverse), interval = paired_scores(rows, fixed, ("zero", "forward", "reverse"))
    return dict(deals=len(zero), zero=float(zero.mean()), forward=interval(forward-zero),
                reverse=interval(reverse-zero), direction=interval(forward-reverse))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    models, groups, history, starts = load_runs(args.root, "paired")
    excluded = {d for s in starts for d in range(s, s+48)}
    tasks = []
    for group, seeds in groups.items():
        runs = [json.loads((args.root / f"{arm}-{group}/metrics.json").read_text())
                for arm in ("paired", "control")]
        start = runs[0]["train_start"]
        block = set(range(start, start + 2*PAIRS))
        if block & excluded:
            raise ValueError("First-batch deals overlap another group or formal evaluation")
        excluded.update(block)
        for seed in seeds:
            batches = [run["training"][seed][0] for run in runs]
            if any(b["batch"] != 5 or (r["sigma"], r["step"]) != (SIGMA, STEP)
                   for b, r in zip(batches, runs)):
                raise ValueError("Expected section 91 batch 5")
            tasks.append((seed, start, *batches))
    args.out.mkdir(parents=True, exist_ok=False)
    with ProcessPoolExecutor(args.workers, mp_context=get_context("spawn"), initializer=setup,
                             initargs=(models, history)) as pool:
        updates = list(pool.map(estimate, tasks))
        (args.out / "updates.json").write_text(json.dumps(updates, indent=2) + "\n")
        jobs = [job for u, task in zip(updates, tasks) for job in cross_jobs(u, task[2])]
        rows = list(pool.map(evaluate, jobs))
    (args.out / "games.json").write_text(json.dumps(rows) + "\n")
    subsets = {"combined": rows, "A_to_B": [r for r in rows if r["source"] == "A"],
               "B_to_A": [r for r in rows if r["source"] == "B"]}
    for label, seeds in {**groups, **{s: [s] for s in models}}.items():
        subsets[label] = [r for r in rows if r["seed"] in seeds]
    report = dict(root=str(args.root), fraction=FRACTION, groups=groups)
    for label, subset in subsets.items():
        report[label] = dict(pool=summarize(subset), h0=summarize(subset, fixed=True))
    (args.out / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report["combined"])


if __name__ == "__main__":
    main()
