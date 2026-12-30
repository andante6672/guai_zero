"""Evaluate H1 or H2 on paired deals against the previous version and frozen observation-only opponents."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
from multiprocessing import get_context
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from guai_zero.game import GamePlay
from guai_zero.strategy.heuristic import choose, decide
from guai_zero.network import NetEvaluator, load_checkpoint
from benchmarks.training.actor_critic_pilot import greedy
from benchmarks.training.singleton_pilot import SingletonPolicy
from benchmarks.arena.teacher_arena import ArenaEngine, rule_choice


def init_worker(args):
    global opponents
    torch.set_num_threads(1)
    baseline = "h1" if args.team_play else "h0"
    opponents = {baseline: choose if args.team_play else rule_choice}
    for group in ("main", "confirm"):
        report = json.loads((args.singleton / f"single-{group}/metrics.json").read_text())
        for seed, weight in report["weights"].items():
            net = load_checkpoint(Path(report["parent"]) / f"actor-{seed}.pt")
            opponents[seed] = greedy(SingletonPolicy(net, weight))
    for name, path in (("history", args.history), ("holdout", args.holdout)):
        net = load_checkpoint(path)
        if net.reveal:
            raise ValueError("Arena opponents must be hidden policies")
        opponents[name] = greedy(NetEvaluator(net))


def evaluate(deal, holdout=False):
    env = GamePlay()
    env.engine = ArenaEngine()
    matches, timings = {}, []
    base, candidate = ("h1", "h2") if "h1" in opponents else ("h0", "h1")
    reasons = Counter()

    def play(obs, actions):
        if len(actions) == 1:
            return actions[0]
        if obs.player % 2 != side:
            return opponents[opponent](obs, actions)
        if model == base:
            return opponents[base](obs, actions)
        start = perf_counter()
        decision = decide(obs, actions, team_play=candidate == "h2")
        ms = round(1000 * (perf_counter() - start), 4)
        timings.append((ms, len(actions), decision.expanded, decision.cache_hits,
                        sum(obs.hand[-2:]), obs.sizes[obs.player]))
        reasons[decision.reason] += 1
        return decision.action

    for opponent in opponents:
        if (opponent == "holdout") != holdout:
            continue
        for model in (candidate, base):
            if model == opponent:
                continue
            games = []
            for side in (0, 1):
                scores = env.run_episode(play, deal, deal % 6)
                games.append(dict(side=side, margin=scores[side] - scores[1-side], head=env.cur_state.head))
            matches[f"{model}/{opponent}"] = games
    return dict(deal=deal, matches=matches, timings=timings, reasons=reasons)


def summarize(rows):
    draws = np.random.default_rng(907).integers(len(rows), size=(10000, len(rows)))

    def metric(values):
        lo, hi = np.percentile(values[draws].mean(axis=1), [2.5, 97.5])
        return [round(float(v), 4) for v in (values.mean(), lo, hi)]

    scores, matches = {}, {}
    for key in rows[0]["matches"]:
        games = [g for row in rows for g in row["matches"][key]]
        margins = np.array([g["margin"] for g in games]).reshape(-1, 2).mean(1)
        scores[key] = margins
        head = [g["margin"] for g in games if g["head"] % 2 == g["side"]]
        lost = [g["margin"] for g in games if g["head"] % 2 != g["side"]]
        matches[key] = dict(games=len(games), margin=metric(margins), head_rate=len(head)/len(games),
                            head_scores=Counter(head), lost_scores=Counter(lost),
                            lost_draw_rate=lost.count(0)/len(lost) if lost else None,
                            lost_mean=float(np.mean(lost)) if lost else None)

    team_play = any(k.startswith("h2/") for k in scores)
    base, candidate = ("h1", "h2") if team_play else ("h0", "h1")

    def gain(opponent):
        return scores[f"{candidate}/{opponent}"] - scores[f"{base}/{opponent}"]

    direct = f"{candidate}/{base}"
    if direct in scores:
        seeds = [key.split("/")[1] for key in scores if key.startswith(base + "/") and key != base + "/history"]
        singleton = np.mean([gain(seed) for seed in seeds], axis=0)
        result = dict(direct=metric(scores[direct]), singleton_gain=metric(singleton),
                      history_gain=metric(gain("history")), pool_gain=metric((singleton + gain("history")) / 2))
    else:
        result = dict(holdout_gain=metric(gain("holdout")))
    data = np.array([sample for row in rows for sample in row["timings"]])
    ms = data[:, 0]
    opening = ms[(data[:, 4] >= 2) & (data[:, 5] == 27)]
    result.update(matches=matches, decisions=len(ms), mean_ms=float(ms.mean()),
                  p95_ms=float(np.percentile(ms, 95)), max_actions=int(data[:, 1].max()),
                  expanded=int(data[:, 2].sum()), cache_hits=int(data[:, 3].sum()),
                  multi_joker_openings=len(opening),
                  multi_joker_p95_ms=float(np.percentile(opening, 95)) if len(opening) else None)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("singleton", "history", "holdout", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--team-play", action="store_true", help="Compare H2 with frozen H1")
    parser.add_argument("--start", type=int, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    report = dict(config={k: str(v) for k, v in vars(args).items()})
    all_rows = []
    with ProcessPoolExecutor(args.workers, mp_context=get_context("spawn"),
                             initializer=init_worker, initargs=(args,)) as pool:
        for i, name in enumerate(("first", "second", "holdout")):
            start = args.start + 200 * i
            batch = []
            task = partial(evaluate, holdout=name == "holdout")
            for row in pool.map(task, range(start, start + 48)):
                batch.append(row)
                if len(batch) % 8 == 0:
                    print(name, len(batch), flush=True)
            (args.out / f"pairs-{start}.json").write_text(json.dumps(batch) + "\n")
            report[name] = summarize(batch)
            if name != "holdout":
                all_rows.extend(batch)
            print({k: v for k, v in report[name].items() if k != "matches"}, flush=True)
    report["combined"] = summarize(all_rows)
    checks = {k: (all(report[b][k][0] > 0 for b in ("first", "second"))
                  and report["combined"][k][1] > 0) for k in ("direct", "pool_gain")}
    checks["holdout_no_clear_drop"] = report["holdout"]["holdout_gain"][2] >= 0
    report["checks"] = checks
    (args.out / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    print(checks)


if __name__ == "__main__":
    main()
