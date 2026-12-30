"""Replay both sides of the first hidden-policy disagreement against the rule player."""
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
from benchmarks.arena.teacher_arena import ArenaEngine, rule_choice

CONTEXTS = ("lead", "teammate", "opponent")


def context(obs):
    last = obs.last_non_pass_player
    if last < 0:
        return "lead"
    return "teammate" if last % 2 == obs.player % 2 else "opponent"


def outcome(state, side):
    return dict(head=state.head, margin=state.scores[side] - state.scores[1-side])


def continuation(env, action, actor, side):
    branch = GamePlay()
    branch.engine = env.engine
    branch.cur_state = env.cur_state
    branch.history = env.history.copy()
    state = branch.step(action)
    while not state.terminal:
        moves = branch.get_legal_actions()
        player = actor if state.team() == side else rule_choice
        state = branch.step(moves[0] if len(moves) == 1 else player(branch.observe(), moves))
    return outcome(state, side)


def first_choice(env, old, new, side):
    """AA and BB reproduce whole games. BA and AB change only the fork action."""
    state = env.cur_state
    while not state.terminal:
        moves = env.get_legal_actions()
        if len(moves) == 1:
            a = moves[0]
        elif state.team() != side:
            a = rule_choice(env.observe(), moves)
        else:
            obs = env.observe()
            a, b = old(obs, moves), new(obs, moves)
            if a != b:
                outcomes = {letter + suffix: continuation(env, action, actor, side)
                            for letter, action in (("a", a), ("b", b))
                            for suffix, actor in (("a", old), ("b", new))}
                return dict(ply=len(env.history), seat=obs.player, context=context(obs),
                            before_head=not obs.finish_order, old=a.cards.hex(), new=b.cards.hex(),
                            choices=len(moves), outcomes=outcomes)
        state = env.step(a)
    return dict(context="same", before_head=False,
                outcomes={name: outcome(state, side) for name in ("aa", "ab", "ba", "bb")})


def init_worker(args):
    global policies
    torch.set_num_threads(1)
    policies = {}
    for seed in args.seeds:
        models = [load_checkpoint(folder / f"actor-{seed}.pt") for folder in (args.parent, args.candidate)]
        if any(m.reveal for m in models):
            raise ValueError("Expected two hidden policies")
        policies[seed] = [greedy(NetEvaluator(m)) for m in models]


def replay(item):
    seed, deal, side, original, candidate = item
    env = GamePlay()
    env.engine = ArenaEngine()
    env.reset(deal, deal % 6)
    row = first_choice(env, *policies[seed], side)
    env.engine.moves.cache_clear()
    outcomes = row["outcomes"]
    if outcomes["aa"] != original or outcomes["bb"] != candidate:
        raise ValueError(f"Replay mismatch at {seed}, {deal}, {side}")
    return dict(seed=seed, deal=deal, side=side, **row)


def pairs(records, seeds):
    games = {}
    for r in records:
        if r["seed"] not in seeds:
            continue
        key = r["seed"], r["deal"], r["side"]
        steps = games.setdefault(key, {})
        if r["step"] in steps:
            raise ValueError("Duplicate game record")
        steps[r["step"]] = dict(head=r["head"], margin=r["margin"])
    deals = {k[1] for k in games}
    if (not games or len(set(seeds)) != len(seeds)
            or set(games) != {(s, d, t) for s in seeds for d in deals for t in (0, 1)}
            or any(set(steps) != {12, 28} for steps in games.values())):
        raise ValueError("Expected paired steps, seeds and sides on each deal")
    return [(*key, steps[12], steps[28]) for key, steps in games.items()]


def difference(row, left, right):
    a, b = (row["outcomes"][key] for key in (left, right))
    side = row["side"]
    return (int(b["head"] % 2 == side) - int(a["head"] % 2 == side), b["margin"] - a["margin"])


def summarize(rows):
    def group(subset):
        result = dict(n=len(subset))
        if not subset:
            return result
        deals, idx = np.unique([r["deal"] for r in subset], return_inverse=True)
        counts = np.bincount(idx)
        draws = np.random.default_rng(907).integers(len(deals), size=(10000, len(deals)))
        sizes = counts[draws].sum(1)
        for name, left, right in (("old", "aa", "ba"), ("new", "ab", "bb"), ("whole", "aa", "bb")):
            heads, margins = np.array([difference(r, left, right) for r in subset]).T
            totals = np.bincount(idx, weights=margins)
            ci = np.percentile(totals[draws].sum(1) / sizes, [2.5, 97.5])
            result[name] = dict(won=int(sum(heads > 0)), lost=int(sum(heads < 0)),
                                points=int(margins.sum()), mean=float(margins.mean()), ci=ci.tolist())
        return result

    pre = [r for r in rows if r["before_head"]]
    result = dict(all=group(rows), pre=group(pre), same=group([r for r in rows if r["context"] == "same"]),
                  post=group([r for r in rows if not r["before_head"] and r["context"] != "same"]))
    for label in CONTEXTS:
        result[label] = group([r for r in pre if r["context"] == label])
    for label, sign in (("gained", 1), ("lost", -1), ("unchanged", 0)):
        result[label] = group([r for r in rows if difference(r, "aa", "bb")[0] == sign])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for path in ("parent", "candidate", "records", "out"):
        parser.add_argument("--" + path, type=Path, required=True)
    parser.add_argument("--seeds", nargs=2, type=int, required=True)
    args = parser.parse_args()
    tasks = pairs(json.loads(args.records.read_text()), args.seeds)
    args.out.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(4, mp_context=get_context("spawn"), initializer=init_worker,
                             initargs=(args,)) as pool:
        rows = list(pool.map(replay, tasks))
    (args.out / "games.json").write_text(json.dumps(rows) + "\n")
    report = summarize(rows)
    (args.out / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    print(args.seeds, report["pre"])


if __name__ == "__main__":
    main()
