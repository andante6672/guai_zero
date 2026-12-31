"""Paired generalization checks for the section 67 trials."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch

from benchmarks.arena.teacher_arena import ArenaEngine, rule_choice
from benchmarks.training.actor_critic_pilot import greedy
from benchmarks.training.parameter_pilot import promotion_checks
from benchmarks.training.singleton_pilot import SingletonPolicy
from guai_zero.game import GamePlay
from guai_zero.network import NetEvaluator, load_checkpoint
from guai_zero.strategy.heuristic import choose


def load_runs(root, variant="mixed"):
    models, groups = {}, {}
    history = starts = None
    for group in ("main", "confirm"):
        control, candidate = [json.loads((root / f"{mode}-{group}/metrics.json").read_text())
                              for mode in ("control", variant)]
        keys = ("parent", "history", "train_start", "eval_starts", "initial", "prior_updates", "sigma", "step")
        if (control["h1_pool"] or control.get("reset_adam") or control.get("same_deal")
                or control.get("residual", False) != (variant == "paired")
                or candidate["h1_pool"] != (variant == "mixed")
                or candidate.get("reset_adam", False) != (variant == "reset")
                or candidate.get("residual", False) != (variant in ("residual", "paired"))
                or candidate.get("same_deal", False) != (variant == "paired")
                or any(control[k] != candidate[k] for k in keys)
                or control["weights"].keys() != candidate["weights"].keys()
                or len(control["weights"]) != 2 or models.keys() & control["weights"].keys()):
            raise ValueError("Expected matched control and candidate training runs")
        if history is not None and (control["history"] != history or control["eval_starts"] != starts):
            raise ValueError("Expected common opponents and evaluation deals")
        history, starts = control["history"], control["eval_starts"]
        groups[group] = list(control["weights"])
        for seed in groups[group]:
            for run in (control, candidate):
                if not run.get("residual"):
                    continue
                params = run["weights"][seed]
                if (params["singleton"] != run["initial"][seed]
                        or params["residual"] != run["training"][seed][-1]["weight"]):
                    raise ValueError("Expected frozen singleton and final action readout")
            models[seed] = (Path(control["parent"]) / f"actor-{seed}.pt",
                            {"parent": control["initial"][seed], "control": control["weights"][seed],
                             variant: candidate["weights"][seed]})
    return models, groups, history, starts


def setup(models, history):
    global players, fixed
    torch.set_num_threads(1)
    fixed = dict(rule=rule_choice, history=greedy(NetEvaluator(load_checkpoint(history))),
                 h1=choose, h2=partial(choose, team_play=True))
    players = {}
    for seed, (path, weights) in models.items():
        model = load_checkpoint(path)
        players[seed] = {k: greedy(SingletonPolicy(model, w)) for k, w in weights.items()}


def evaluate(deal, opponents, variant="mixed"):
    env = GamePlay()
    env.engine = ArenaEngine()
    results = {}
    for seed, team in players.items():
        matches = [(a, b) for a in team for b in opponents]
        if "rule" in opponents:
            matches.extend([(variant, "parent"), ("control", "parent"), (variant, "control")])
        results[seed] = {}
        for a, b in matches:
            rival = fixed[b] if b in fixed else team[b]
            games = []
            for side in (0, 1):
                def play(obs, moves):
                    if len(moves) == 1:
                        return moves[0]
                    return (team[a] if obs.player % 2 == side else rival)(obs, moves)

                scores = env.run_episode(play, deal, deal % 6)
                games.append(dict(side=side, margin=scores[side]-scores[1-side], head=env.cur_state.head))
            results[seed][f"{a}/{b}"] = games
    return dict(deal=deal, results=results)


def summarize(rows, seeds, variant="mixed"):
    draws = np.random.default_rng(907).integers(len(rows), size=(10000, len(rows)))

    def metric(x):
        lo, hi = np.percentile(x[draws].mean(1), [2.5, 97.5])
        return [round(float(v), 4) for v in (x.mean(), lo, hi)]

    def compare(group):
        scores = {k: np.array([np.mean([g["margin"] for s in group for g in r["results"][s][k]])
                               for r in rows]) for k in rows[0]["results"][group[0]]}
        for opp in ("rule", "history", "h1", "h2"):
            if f"{variant}/{opp}" in scores:
                scores[f"gain/{opp}"] = scores[f"{variant}/{opp}"] - scores[f"control/{opp}"]
        if f"{variant}/parent" in scores:
            scores["direct"] = scores[f"{variant}/parent"]
            scores["control_gain"] = (scores["gain/rule"] + scores["gain/history"]) / 2
            scores["rule_gain"] = scores[f"{variant}/rule"] - scores["parent/rule"]
            scores["parent_gain"] = (scores["rule_gain"] + scores[f"{variant}/history"] - scores["parent/history"]) / 2
        return {k: metric(v) for k, v in scores.items()}

    return dict(combined=compare(seeds), by_seed={s: compare([s]) for s in seeds})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--reset-adam", action="store_true", help="Evaluate the paired Adam experiment")
    modes.add_argument("--residual", action="store_true", help="Evaluate the action readout")
    modes.add_argument("--same-deal", action="store_true", help="Compare same-deal and distinct-deal readouts")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    variant = "reset" if args.reset_adam else "mixed"
    if args.residual:
        variant = "residual"
    if args.same_deal:
        variant = "paired"
    models, groups, history, starts = load_runs(args.root, variant)
    summary = partial(summarize, variant=variant)
    out = args.root / "arena"
    out.mkdir(exist_ok=False)
    report = {}
    primary = []
    with ProcessPoolExecutor(args.workers, mp_context=get_context("spawn"), initializer=setup,
                             initargs=(models, history)) as pool:
        for name, start in zip(("first", "second", "h1", "h2"), starts):
            opponents = (name,) if name in ("h1", "h2") else ("rule", "history")
            rows = []
            for row in pool.map(partial(evaluate, opponents=opponents, variant=variant), range(start, start+48)):
                rows.append(row)
                if len(rows) % 12 == 0:
                    print(name, len(rows), flush=True)
            (out / f"pairs-{start}.json").write_text(json.dumps(rows) + "\n")
            if "rule" in opponents:
                primary.extend(rows)
            report[name] = summary(rows, list(models))
            print(name, report[name]["combined"], flush=True)
    report["combined"] = summary(primary, list(models))
    report["groups"] = {}
    for name, seeds in groups.items():
        group = dict(first=summary(primary[:48], seeds), second=summary(primary[48:], seeds),
                     combined=summary(primary, seeds))
        group["checks"] = promotion_checks(group)
        report["groups"][name] = group
    (out / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report["combined"]["combined"])


if __name__ == "__main__":
    main()
