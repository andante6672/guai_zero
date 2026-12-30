"""Compare action argmax, total play mass and an optional learned pass head."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch

from guai_zero.game import GamePlay
from guai_zero.game.rule import COMBO_SIZE
from guai_zero.strategy.heuristic import choose
from guai_zero.network import NetEvaluator, load_checkpoint
from benchmarks.training.actor_critic_pilot import greedy
from benchmarks.diagnostics.first_choice import context
from benchmarks.training.singleton_pilot import SingletonPolicy
from benchmarks.arena.teacher_arena import ArenaEngine, rule_choice


def choices(moves, probabilities):
    """Return both decisions on the same observation. A group tie keeps argmax."""
    best = int(np.argmax(probabilities))
    if not moves[best].is_pass or len(moves) <= 2:
        return moves[best], moves[best]
    plays = np.delete(probabilities, best)
    if plays.sum(dtype=np.float64) <= probabilities[best]:
        return moves[best], moves[best]
    index = int(plays.argmax())
    return moves[best], moves[index + int(index >= best)]


def grouped_choice(policy, obs, moves):
    return choices(moves, policy(obs, moves)[0])[1]


def check_pass_training(training, controls):
    """Match the split-head student to both original groups before playing."""
    seeds = [seed for control in controls for seed in control["runs"]]
    if (not training.get("pass_head") or not training.get("remaining_hand")
            or sorted(seeds) != sorted(training["runs"])):
        raise ValueError("Expected a pass-head student with matching remaining-hand seeds")
    for control in controls:
        if (control.get("pass_head") or not control.get("remaining_hand")
                or Path(control["data"]).resolve() != Path(training["data"]).resolve()
                or any(control[k] != training[k] for k in ("train", "validation", "epochs", "lr"))):
            raise ValueError("Expected matching data and training budgets")


def setup(models, singleton, pass_head=None):
    global policies, references, students
    torch.set_num_threads(1)
    policies, references, students = {}, {}, {}
    for path in models:
        training = json.loads((path / "training.json").read_text())
        for seed in training["runs"]:
            net = load_checkpoint(path / f"actor-{seed}.pt")
            if net.reveal or not net.uses_remaining_hand or net.pass_head is not None or seed in policies:
                raise ValueError("Expected distinct hidden remaining-hand models")
            policies[seed] = NetEvaluator(net)
            if pass_head is not None:
                student = load_checkpoint(pass_head / f"actor-{seed}.pt")
                if student.reveal or not student.uses_remaining_hand or student.pass_head is None:
                    raise ValueError("Expected a hidden remaining-hand student with a pass head")
                students[seed] = NetEvaluator(student)
    for group in ("main", "confirm"):
        prior = json.loads((singleton / f"single-{group}/metrics.json").read_text())
        for seed, weight in prior["weights"].items():
            net = load_checkpoint(Path(prior["parent"]) / f"actor-{seed}.pt")
            references[seed] = greedy(SingletonPolicy(net, weight))


def game(env, deal, side, policy, opponent, grouped):
    counts = Counter()

    def play(obs, moves):
        if len(moves) == 1:
            return moves[0]
        if obs.player % 2 != side:
            return opponent(obs, moves)
        flat, mass = choices(moves, policy(obs, moves)[0])
        selected = mass if grouped else flat
        ctx = context(obs)
        counts[ctx] += 1
        counts[ctx + "_pass"] += int(selected.is_pass)
        counts[ctx + "_change"] += int(flat != mass)
        if ctx != "lead":
            n = len(moves) - 1
            bucket = "1" if n == 1 else "2-5" if n <= 5 else "6-20" if n <= 20 else "21+"
            counts[f"{ctx}/{bucket}"] += 1
            counts[f"{ctx}/{bucket}/change"] += int(flat != mass)
        size = obs.sizes[obs.player]
        if any(COMBO_SIZE.get(m.combo_type) == size for m in moves):
            counts["finish"] += 1
            counts["missed"] += int(COMBO_SIZE.get(selected.combo_type) != size)
        return selected

    scores = env.run_episode(play, deal, deal % 6)
    return dict(side=side, margin=scores[side] - scores[1-side], head=env.cur_state.head, counts=counts)


def evaluate(deal, holdout=False):
    env = GamePlay()
    env.engine = ArenaEngine()
    results = {}
    for seed, policy in policies.items():
        matches = {}
        opponents = {"h2": partial(choose, team_play=True)} if holdout else {
            "h0": rule_choice, "h1": choose, "reference": references[seed]}
        variants = {"mass": policy, "head": students[seed]} if students else {"flat": policy, "mass": policy}
        for name, opponent in opponents.items():
            for mode, actor in variants.items():
                matches[f"{mode}/{name}"] = [
                    game(env, deal, side, actor, opponent, mode != "flat") for side in (0, 1)]
        if not holdout:
            control = partial(grouped_choice, policy) if students else greedy(policy)
            matches["direct"] = [game(env, deal, side, students.get(seed, policy), control, True)
                                 for side in (0, 1)]
        results[seed] = matches
    return dict(deal=deal, results=results)


def summarize(rows):
    seeds = list(rows[0]["results"])
    keys = list(rows[0]["results"][seeds[0]])
    candidate, control = ("head", "mass") if any(k.startswith("head/") for k in keys) else ("mass", "flat")
    draws = np.random.default_rng(907).integers(len(rows), size=(10000, len(rows)))

    def metric(x):
        lo, hi = np.percentile(x[draws].mean(1), [2.5, 97.5])
        return [round(float(v), 4) for v in (x.mean(), lo, hi)]

    def compare(group):
        values = {}
        for key in keys:
            values[key] = np.array([np.mean([g["margin"] for s in group
                                              for g in row["results"][s][key]]) for row in rows])
        for key in keys:
            if key.startswith(candidate + "/"):
                name = key.split("/")[1]
                values[f"gain/{name}"] = values[key] - values[f"{control}/{name}"]
        if "direct" in values:
            values["gain/pool"] = (values["gain/h0"] + values["gain/h1"]) / 2
        return {k: metric(v) for k, v in values.items()}

    counts, heads = {}, {}
    for key in keys:
        c = Counter()
        games = [g for row in rows for seed in seeds for g in row["results"][seed][key]]
        for g in games:
            c.update(g["counts"])
        counts[key] = c
        heads[key] = sum(g["side"] == g["head"] % 2 for g in games) / len(games)
    return dict(combined=compare(seeds), by_seed={s: compare([s]) for s in seeds},
                counts=counts, head_rates=heads)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, nargs="+", required=True)
    parser.add_argument("--pass-head", type=Path, help="Compare this student against grouped controls")
    parser.add_argument("--singleton", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--start", type=int, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    starts = [args.start + 200*i for i in range(3)]
    deals = {s+i for s in starts for i in range(48)}
    controls = [json.loads((path / "training.json").read_text()) for path in args.models]
    if args.pass_head is not None:
        check_pass_training(json.loads((args.pass_head / "training.json").read_text()), controls)
    for training in controls:
        if deals.intersection(training["train"] + training["validation"]):
            parser.error("Evaluation requires fresh deals")
    args.out.mkdir(parents=True, exist_ok=False)
    report = dict(models=list(map(str, args.models)), singleton=str(args.singleton), starts=starts)
    if args.pass_head is not None:
        report["pass_head"] = str(args.pass_head)
    rows = []
    with ProcessPoolExecutor(args.workers, mp_context=get_context("spawn"), initializer=setup,
                             initargs=(args.models, args.singleton, args.pass_head)) as pool:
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
