"""Paired evaluation of cloned policies against frozen networks."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch

from guai_zero.game import GamePlay
from guai_zero.strategy.heuristic import choose
from guai_zero.network import NetEvaluator, load_checkpoint
from benchmarks.training.actor_critic_pilot import greedy
from benchmarks.training.singleton_pilot import SingletonPolicy
from benchmarks.arena.teacher_arena import ArenaEngine, rule_choice


def setup(models, singleton, seeds, control=None):
    global players, students, references
    torch.set_num_threads(1)
    players = dict(h0=rule_choice, h1=choose, h2=partial(choose, team_play=True))
    students, references = [], []
    for seed in seeds:
        name = f"bc-{seed}"
        model = load_checkpoint(models / f"actor-{seed}.pt")
        if model.reveal:
            raise ValueError("Expected a hidden student")
        players[name] = greedy(NetEvaluator(model))
        students.append(name)
    if control is not None:
        for seed in seeds:
            name = f"ref-{seed}"
            model = load_checkpoint(control / f"actor-{seed}.pt")
            if model.reveal:
                raise ValueError("Expected a hidden control")
            players[name] = greedy(NetEvaluator(model))
            references.append(name)
        return
    for group in ("main", "confirm"):
        cfg = json.loads((singleton / f"single-{group}/metrics.json").read_text())
        for seed, weight in cfg["weights"].items():
            name = f"ref-{seed}"
            net = load_checkpoint(Path(cfg["parent"]) / f"actor-{seed}.pt")
            players[name] = greedy(SingletonPolicy(net, weight))
            references.append(name)


def evaluate(deal, holdout):
    env = GamePlay()
    env.engine = ArenaEngine()
    matches = {}

    def play(obs, moves):
        if len(moves) == 1:
            return moves[0]
        return players[left if obs.player % 2 == side else right](obs, moves)

    for left in students + references:
        opponents = ["h2"] if holdout else ["h0", "h1"] + (references if left in students else [])
        for right in opponents:
            games = []
            for side in (0, 1):
                scores = env.run_episode(play, deal, deal % 6)
                games.append(dict(side=side, margin=scores[side]-scores[1-side], head=env.cur_state.head))
            matches[f"{left}/{right}"] = games
    return dict(deal=deal, matches=matches)


def summarize(rows):
    draws = np.random.default_rng(907).integers(len(rows), size=(10000, len(rows)))

    def metric(x):
        lo, hi = np.percentile(x[draws].mean(1), [2.5, 97.5])
        return [round(float(v), 4) for v in (x.mean(), lo, hi)]

    scores, heads = {}, {}
    for key in rows[0]["matches"]:
        games = [g for row in rows for g in row["matches"][key]]
        scores[key] = np.array([g["margin"] for g in games]).reshape(-1, 2).mean(1)
        heads[key] = np.mean([g["head"] % 2 == g["side"] for g in games])
    refs = sorted({k.split("/")[0] for k in scores if k.startswith("ref-")})
    learners = sorted({k.split("/")[0] for k in scores if k.startswith("bc-")})
    opponents = ("h2",) if f"{learners[0]}/h2" in scores else ("h0", "h1")

    def versus(names, others):
        return np.mean([scores[f"{a}/{b}"] for a in names for b in others], axis=0)

    def comparison(names):
        out = {k: metric(versus(names, [k])) for k in opponents}
        out["gain"] = metric(versus(names, opponents) - versus(refs, opponents))
        if "h1" in opponents:
            out["direct"] = metric(versus(names, refs))
        return out

    report = dict(combined=comparison(learners), by_seed={s: comparison([s]) for s in learners},
                  margins={k: metric(v) for k, v in scores.items()}, head_rates=heads)
    if [s.replace("bc-", "ref-") for s in learners] == refs:
        report["paired_seeds"] = {}
        for student, control in zip(learners, refs):
            diff = versus([student], opponents) - versus([control], opponents)
            pair = dict(gain=metric(diff))
            if "h1" in opponents:
                pair["direct"] = metric(scores[f"{student}/{control}"])
            report["paired_seeds"][student] = pair
    return report


def matched_training(training, control):
    """Match both from-scratch clones and the paired continuation experiment."""
    required = ("train", "validation", "epochs", "lr")
    if any(training[k] != control[k] for k in required):
        return False
    if training["runs"].keys() != control["runs"].keys():
        return False
    if "parent" in training or "parent" in control:
        return all(k in training and training[k] == control.get(k) for k in ("parent", "added"))
    return Path(training["data"]).resolve() == Path(control["data"]).resolve()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("models", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    ref = parser.add_mutually_exclusive_group(required=True)
    ref.add_argument("--singleton", type=Path)
    ref.add_argument("--control", type=Path)
    parser.add_argument("--start", type=int, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    training = json.loads((args.models / "training.json").read_text())
    starts = [args.start + 200*i for i in range(3)]
    deals = {s+j for s in starts for j in range(48)}
    if deals.intersection(training["train"] + training["validation"]):
        parser.error("Evaluation requires fresh deals")
    if args.control:
        control = json.loads((args.control / "training.json").read_text())
        if not matched_training(training, control):
            parser.error("Expected matched control models")
    args.out.mkdir(parents=True, exist_ok=False)
    report = dict(models=str(args.models), starts=starts)
    if args.control:
        report["control"] = str(args.control)
    else:
        report["singleton"] = str(args.singleton)
    rows = []
    with ProcessPoolExecutor(args.workers, mp_context=get_context("spawn"), initializer=setup,
                             initargs=(args.models, args.singleton, list(training["runs"]), args.control)) as pool:
        for name, start in zip(("first", "second", "holdout"), starts):
            batch = []
            for row in pool.map(partial(evaluate, holdout=name == "holdout"), range(start, start+48)):
                batch.append(row)
                if len(batch) % 12 == 0:
                    print(name, len(batch), flush=True)
            (args.out / f"pairs-{start}.json").write_text(json.dumps(batch) + "\n")
            report[name] = summarize(batch)
            if name != "holdout":
                rows.extend(batch)
            print(name, report[name]["combined"], flush=True)
    report["combined"] = summarize(rows)
    (args.out / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report["combined"]["combined"])


if __name__ == "__main__":
    main()
