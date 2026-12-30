"""Cross a response policy with the rest of play against H0."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch

from guai_zero.game import GamePlay
from guai_zero.network import NetEvaluator, load_checkpoint
from benchmarks.training.actor_critic_pilot import greedy
from benchmarks.diagnostics.first_choice import context, outcome
from benchmarks.arena.teacher_arena import ArenaEngine, rule_choice

SEEDS = (901, 907, 911, 919)
MODES = ("aa", "ba", "ab", "bb")


def select(obs, moves, side, response, rest, *, focus=None):
    if len(moves) == 1:
        return moves[0]
    if obs.player % 2 != side:
        return rule_choice(obs, moves)
    if focus is not None:
        return (response if context(obs) == focus else rest)(obs, moves)
    if not obs.finish_order and context(obs) == "opponent":
        return response(obs, moves)
    return rest(obs, moves)


def init_worker(args):
    global policies
    torch.set_num_threads(1)
    policies = {}
    if getattr(args, "residual", None):
        from benchmarks.arena.h1_pool import load_runs
        from benchmarks.training.singleton_pilot import SingletonPolicy

        models, _, _, _ = load_runs(args.residual, "residual")
        for seed in SEEDS:
            path, weights = models[str(seed)]
            net = load_checkpoint(path)
            policies[seed] = dict(a=greedy(SingletonPolicy(net, weights["parent"])),
                                  b=greedy(SingletonPolicy(net, weights["residual"])))
        return
    for seed in SEEDS:
        subset = "main" if seed in SEEDS[:2] else "confirm"
        old = args.parent if subset == "main" else args.confirm_parent
        folders = {"a": old, "b": args.candidates / (subset + "-fresh")}
        policies[seed] = {}
        for key, folder in folders.items():
            net = load_checkpoint(folder / f"actor-{seed}.pt")
            if net.reveal:
                raise ValueError("Expected a hidden policy")
            policies[seed][key] = greedy(NetEvaluator(net))


def play(deal, focus=None):
    env = GamePlay()
    env.engine = ArenaEngine()
    rows = []
    for seed, nets in policies.items():
        for side in (0, 1):
            results = {}
            for mode in MODES:
                response, rest = (nets[k] for k in mode)
                def choose(obs, moves):
                    return select(obs, moves, side, response, rest, focus=focus)
                env.run_episode(choose, deal, deal % 6)
                results[mode] = outcome(env.cur_state, side)
            rows.append(dict(deal=deal, seed=seed, side=side, outcomes=results))
    env.engine.moves.cache_clear()
    return rows


def summarize(batches, seeds=SEEDS):
    # Every row in a batch shares its deal. Resample entire batches, never individual games.
    draws = np.random.default_rng(907).integers(len(batches), size=(10000, len(batches)))
    def estimate(x):
        lo, hi = np.percentile(x[draws].mean(1), (2.5, 97.5))
        return [round(float(v), 5) for v in (x.mean(), lo, hi)]
    def scores(r, m):
        end = r["outcomes"][m]
        return end["margin"], int(end["head"] % 2 == r["side"])
    values = {m: np.array([[scores(r, m) for r in batch if r["seed"] in seeds]
                           for batch in batches]).mean(1) for m in MODES}
    for name, a, b in (("response_old", "aa", "ba"), ("response_new", "ab", "bb"),
                       ("rest_old", "aa", "ab"), ("rest_new", "ba", "bb"), ("whole", "aa", "bb")):
        values[name] = values[b] - values[a]
    values["response"] = (values["response_old"] + values["response_new"]) / 2
    values["rest"] = (values["rest_old"] + values["rest_new"]) / 2
    return {k: dict(margin=estimate(v[:, 0]), head=estimate(v[:, 1])) for k, v in values.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for path in ("parent", "confirm-parent", "candidates"):
        parser.add_argument("--" + path, type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--start", type=int)
    parser.add_argument("--residual", type=Path, help="Cross action readouts on the two H0 evaluation blocks")
    parser.add_argument("--focus", choices=("lead", "teammate", "opponent"))
    args = parser.parse_args()
    original = (args.parent, args.confirm_parent, args.candidates, args.start)
    if args.residual:
        if any(x is not None for x in original) or not args.focus:
            parser.error("Use --residual with --focus and --out")
        from benchmarks.arena.h1_pool import load_runs
        _, _, _, starts = load_runs(args.residual, "residual")
        deals = [d for start in starts[:2] for d in range(start, start+48)]
    else:
        if args.focus or any(x is None for x in original):
            parser.error("Provide --parent, --confirm-parent, --candidates and --start")
        deals = range(args.start, args.start + 192)
    args.out.mkdir(parents=True, exist_ok=True)
    batches = []
    with ProcessPoolExecutor(4, mp_context=get_context("spawn"), initializer=init_worker,
                             initargs=(args,)) as pool:
        for batch in pool.map(play, deals, [args.focus] * len(deals)):
            batches.append(batch)
            if len(batches) % 32 == 0:
                print(len(batches), flush=True)
    (args.out / "games.json").write_text(json.dumps(batches) + "\n")
    report = dict(combined=summarize(batches), main=summarize(batches, SEEDS[:2]),
                  confirm=summarize(batches, SEEDS[2:]),
                  by_seed={s: summarize(batches, [s]) for s in SEEDS},
                  config={k: str(v) for k, v in vars(args).items()})
    (args.out / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report["combined"])


if __name__ == "__main__":
    main()
