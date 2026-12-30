"""Audit frozen hidden policies on common decisions and test equal probability averaging."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch

from guai_zero.game import GamePlay
from guai_zero.network import NetEvaluator, load_checkpoint
from benchmarks.arena.teacher_arena import ArenaEngine, rule_choice

SEEDS = (901, 907, 911, 919)
STARTS = (36400, 39600)
MEMBERS = tuple(f"{start}/{seed}" for start in STARTS for seed in SEEDS)
GROUPS = {"mean": MEMBERS, "mean_a": MEMBERS[:4], "mean_b": MEMBERS[4:]}
AUDIT = (39200, 40000)
ARENA = (40400, 40600)


def mean_choice(policies):
    """Rows are normalized policies on the same ordered legal moves."""
    return int(np.mean(policies, axis=0, dtype=np.float64).argmax())


def alternatives(parent, policies):
    """One record per distinct alternative to the parent, regardless of vote count."""
    top = int(parent.argmax())
    votes = policies.argmax(axis=1)
    mean = mean_choice(policies)
    for index in sorted(set(votes.tolist() + [mean]) - {top}):
        change = (policies[:, index] - policies[:, top]) - (parent[index] - parent[top])
        yield dict(index=index, votes=int((votes == index).sum()), mean=index == mean,
                   support=int((change > 0).sum()), oppose=int((change < 0).sum()),
                   gap=float(parent[top] - parent[index]), shift=change.tolist())


def init(args):
    global nets
    torch.set_num_threads(1)
    paths = {"parent": args.parent, "history": args.history}
    for start in STARTS:
        for seed in SEEDS:
            paths[f"{start}/{seed}"] = args.grid / f"fixed{start}" / f"actor-{seed}.pt"
    nets = {key: NetEvaluator(load_checkpoint(path)) for key, path in paths.items()}
    if any(net.model.reveal for net in nets.values()):
        raise ValueError("All checkpoints must use player observations")


def run(deal, *, audit):
    env = GamePlay()
    engine = env.engine = ArenaEngine()
    start = env.reset(deal, leader=deal % 6)

    @lru_cache(maxsize=16384)
    def policy(name, obs):
        actions = engine.moves(obs.hand, obs.last_combo_type, obs.last_key_rank_level)
        return nets[name](obs, actions)[0]

    def choose(state, moves, name):
        if len(moves) == 1:
            return moves[0]
        env.cur_state = state
        obs = env.observe()
        if name == "rule":
            return rule_choice(obs, moves)
        if name in GROUPS:
            return moves[mean_choice([policy(k, obs) for k in GROUPS[name]])]
        return moves[int(policy(name, obs).argmax())]

    def finish(state, team, actor, opponent):
        while not state.terminal:
            moves = engine.get_legal_actions(state)
            action = choose(state, moves, actor if state.team() == team else opponent)
            state = engine.apply_action(state, action)
        return state.scores[team] - state.scores[1 - team]

    def inspect(team, opponent):
        margin = finish(start, team, "parent", opponent)
        state = start
        counts, changes = Counter(), []
        ply = 0
        while not state.terminal:
            moves = engine.get_legal_actions(state)
            ours = state.team() == team
            move = choose(state, moves, "parent" if ours else opponent)
            if ours and len(moves) > 1:
                obs = env.observe()
                parent = policy("parent", obs).astype(float)
                members = np.stack([policy(k, obs) for k in MEMBERS]).astype(float)
                old = int(parent.argmax())
                assert moves[old] == move
                tops = members.argmax(1)
                counts["decisions"] += 1
                counts["all_parent"] += int((tops == old).all())
                counts["unanimous_change"] += int((tops == tops[0]).all() and tops[0] != old)
                counts["disagree"] += int((tops != tops[0]).any())
                counts["mean_changed"] += int(mean_choice(members) != old)
                counts["member_changes"] += int((tops != old).sum())
                counts["tv_sum"] += float(np.abs(members - parent).sum() / (2 * len(MEMBERS)))
                kind = ("lead" if obs.last_non_pass_player < 0 else
                        "mate" if obs.last_non_pass_player % 2 == team else "opponent")
                for item in alternatives(parent, members):
                    action = moves[item["index"]]
                    after = finish(engine.apply_action(state, action), team, "parent", opponent)
                    direction = "to_pass" if action.is_pass else "from_pass" if move.is_pass else "switch"
                    changes.append(dict(**item, ply=ply, kind=kind, direction=direction,
                                        old=old, after=after, delta=after - margin))
            state = engine.apply_action(state, move)
            ply += 1
        assert state.scores[team] - state.scores[1 - team] == margin
        return dict(margin=margin, counts=counts, changes=changes)

    try:
        if audit:
            return dict(seed=deal, **{opp: [inspect(team, opp) for team in (0, 1)]
                                     for opp in ("rule", "history")})
        scores = {f"{model}:{opp}": [finish(start, team, model, opp) for team in (0, 1)]
                  for model in ("parent", *MEMBERS, *GROUPS) for opp in ("rule", "history", "parent")}
        return dict(seed=deal, scores=scores)
    finally:
        policy.cache_clear()
        engine.moves.cache_clear()


def audit_deal(deal):
    return run(deal, audit=True)


def arena_deal(deal):
    return run(deal, audit=False)


def estimate(values, draws):
    """Resample whole deals, including both sides, all models and their opponents."""
    values = np.asarray(values)
    lo, hi = np.percentile(values[draws].mean(axis=1), [2.5, 97.5])
    return [round(float(x), 6) for x in (values.mean(), lo, hi)]


def audit_summary(rows, opponents=("rule", "history")):
    counts = Counter()
    bins = {}
    for i, row in enumerate(rows):
        for opponent in opponents:
            for game in row[opponent]:
                counts.update(game["counts"])
                for change in game["changes"]:
                    # The same four sampling seeds occur under both training deal sets.
                    shifts = np.reshape(change["shift"], (len(STARTS), len(SEEDS)))
                    by_seed = shifts.mean(axis=0)
                    labels = ["all", f"votes_{change['votes']}"]
                    if change["support"] == len(MEMBERS):
                        labels.append("all_positive")
                    elif change["support"] and change["oppose"]:
                        labels.append("mixed")
                    if (by_seed > 0).all():
                        labels.append("four_positive")
                    elif by_seed.min() < 0 < by_seed.max():
                        labels.append("four_mixed")
                    if change["mean"]:
                        labels.extend(("mean", "mean_" + change["kind"]))
                    for label in labels:
                        if label not in bins:
                            bins[label] = np.zeros((len(rows), 4), dtype=int)
                        delta = change["delta"]
                        bins[label][i] += (1, delta, int(delta > 0), int(delta < 0))
    groups = {}
    for label, bins_by_deal in bins.items():
        n, diff, wins, losses = bins_by_deal.sum(axis=0).tolist()
        active = bins_by_deal[bins_by_deal[:, 0] > 0]
        draws = np.random.default_rng(907).integers(len(active), size=(10000, len(active)))
        groups[label] = dict(changes=n, better=wins, worse=losses, deals=len(active),
                             per_change=diff / n, deal_mean=estimate(active[:, 1] / active[:, 0], draws))
    return dict(counts=dict(counts), groups=groups)


def arena_summary(rows):
    draws = np.random.default_rng(907).integers(len(rows), size=(10000, len(rows)))
    results = {}
    for opp in ("parent", "rule", "history", "pool"):
        opponents = ("rule", "history") if opp == "pool" else (opp,)
        scores = {key: np.array([np.mean([r["scores"][f"{key}:{o}"] for o in opponents])
                                  for r in rows]) for key in ("parent", *MEMBERS, *GROUPS)}
        scores["individuals"] = np.mean([scores[k] for k in MEMBERS], axis=0)
        scores["vs_individuals"] = scores["mean"] - scores["individuals"]
        scores["vs_parent"] = scores["mean"] - scores["parent"]
        for key in ("mean_a", "mean_b"):
            scores[key + "_gain"] = scores[key] - np.mean([scores[k] for k in GROUPS[key]], axis=0)
        results[opp] = {name: estimate(values, draws) for name, values in scores.items()}
    return results


def report(out):
    def read(phase, starts):
        rows = []
        for start in starts:
            batch = json.loads((out / f"{phase}-{start}.json").read_text())
            if [r["seed"] for r in batch] != list(range(start, start + 48)):
                raise ValueError("Expected a complete ordered block of 48 deals")
            rows.extend(batch)
        return rows

    audit, arena = read("audit", AUDIT), read("arena", ARENA)
    metrics = dict(audit=audit_summary(audit), rule=audit_summary(audit, ("rule",)),
                   history=audit_summary(audit, ("history",)),
                   first=arena_summary(arena[:48]), second=arena_summary(arena[48:]),
                   combined=arena_summary(arena))
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("parent", "history", "grid", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(4, mp_context=get_context("spawn"), initializer=init, initargs=(args,)) as pool:
        for phase, starts, func in (("audit", AUDIT, audit_deal), ("arena", ARENA, arena_deal)):
            for start in starts:
                rows = []
                for row in pool.map(func, range(start, start + 48)):
                    rows.append(row)
                    if len(rows) % 8 == 0:
                        print(phase, start, len(rows), flush=True)
                (args.out / f"{phase}-{start}.json").write_text(json.dumps(rows) + "\n")
    report(args.out)


if __name__ == "__main__":
    main()
