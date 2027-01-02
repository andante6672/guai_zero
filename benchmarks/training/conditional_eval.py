"""Fixed development deals only. Pair sides and seeds before resampling deals."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from multiprocessing import get_context
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from guai_zero.game import GamePlay
from benchmarks.arena.teacher_arena import ArenaEngine
from benchmarks.training.conditional_pilot import (
    ConditionalPolicy, DEV_START, OPPONENTS, SEEDS, STAGES, peak_mb, settings, setup,
)

DEALS = 48
SAMPLED = 12


def initialize(parent, out, stage, temperature=1.):
    global players, sampled_deals
    sampled_deals = DEALS if temperature == .3 else SAMPLED
    torch.set_num_threads(1)
    players = {}
    for seed in SEEDS:
        initial, enemies, source = setup(parent, seed, "S", temperature)
        # The zero scalar implements P and applies the same sampling temperature.
        policies = {"P": initial}
        for variant, batch in settings(stage, temperature):
            name = f"{variant}-{batch}"
            snapshot = torch.load(out / f"{name}-{seed}/{stage}.pt", weights_only=True)
            config = snapshot["config"]
            if (config["seed"], config["variant"], config["games"], config["source"],
                    snapshot["offset"], config["temperature"]) != (seed, variant, batch, source, stage, temperature):
                raise ValueError("Invalid development checkpoint")
            actor = ConditionalPolicy(initial.parent, variant, temperature)
            actor.head.load_state_dict(snapshot["head"])
            policies[name] = actor
        players[seed] = policies, enemies


@torch.inference_mode()
def evaluate(deal):
    env = GamePlay()
    env.engine = ArenaEngine()
    rows = {}
    for seed, (actors, enemies) in players.items():
        rows[str(seed)] = {}
        for name, actor in actors.items():
            row = {}
            for opp in OPPONENTS:
                for sample in (False, True):
                    if sample and deal >= DEV_START + sampled_deals:
                        continue
                    margins = []
                    for team in (0, 1):
                        rng = np.random.default_rng([seed, deal, team])

                        def select(obs, moves):
                            if len(moves) == 1:
                                return moves[0]
                            if obs.player % 2 != team:
                                return enemies[opp](obs, moves)
                            if sample:
                                probs, _ = actor(obs, moves)
                                p = probs.astype(np.float64)
                                return moves[rng.choice(len(p), p=p/p.sum())]
                            logits = actor.scores(obs, moves)[0]
                            return moves[logits.softmax(0).argmax().item()]

                        scores = env.run_episode(select, deal, deal % 6)
                        margins.append(scores[team] - scores[1-team])
                    row[("sample_" if sample else "") + opp] = margins
            rows[str(seed)][name] = row
    return dict(deal=deal, rows=rows, peak_mb=peak_mb())


def differences(rows, seed, name):
    def scores(actor, opp):
        return np.array([r["rows"][seed][actor][opp] for r in rows
                         if opp in r["rows"][seed][actor]]).mean(1)

    rule = scores(name, "rule") - scores("P", "rule")
    history = scores(name, "history") - scores("P", "history")
    direct = scores(name, "parent")
    result = dict(direct=direct, gain=(rule+history)/2, rule=rule, history=history,
                  greedy_gain=(direct+rule+history)/3)
    if not any("sample_parent" in r["rows"][seed][name] for r in rows):
        return result
    sampled = [scores(name, "sample_"+opp) for opp in OPPONENTS]
    sample_gap = np.mean([s - scores(name, opp)[:len(s)] for s, opp in zip(sampled, OPPONENTS)], axis=0)
    sample_gain = np.mean([s - scores("P", "sample_"+opp) for s, opp in zip(sampled, OPPONENTS)], axis=0)
    return dict(result, sample_gap=sample_gap, sample_gain=sample_gain)


def interval(values):
    draws = np.random.default_rng(907).integers(len(values), size=(10000, len(values)))
    lo, hi = np.percentile(values[draws].mean(1), (2.5, 97.5))
    return [round(float(v), 5) for v in (values.mean(), lo, hi)]


def summarize(rows, previous):
    if [r["deal"] for r in rows] != list(range(DEV_START, DEV_START+DEALS)):
        raise ValueError("Unexpected development deals")
    if previous and any(a["deal"] != b["deal"] or a["rows"][s]["P"] != b["rows"][s]["P"]
                        for a, b in zip(rows, previous, strict=True) for s in a["rows"]):
        raise ValueError("Development controls changed")
    summary = {}
    for name in rows[0]["rows"][str(SEEDS[0])]:
        by_seed = {}
        for s in map(str, SEEDS):
            values = differences(rows, s, name)
            old = differences(previous, s, name) if previous else differences(rows, s, "P")
            for key in ("direct", "gain"):
                values["delta_"+key] = values[key] - old[key]
            by_seed[s] = values
        by_seed["combined"] = {k: np.mean([v[k] for v in by_seed.values()], axis=0)
                               for k in values}
        summary[name] = {s: {k: interval(v) for k, v in data.items()} for s, data in by_seed.items()}
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--stage", type=int, choices=STAGES, required=True)
    parser.add_argument("--temperature", type=float, choices=(1., .3), default=1.)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    index = STAGES.index(args.stage)
    previous = (json.loads((args.out / f"dev-{STAGES[index-1]}.json").read_text())["rows"]
                if index else None)
    start = perf_counter()
    with ProcessPoolExecutor(args.workers, mp_context=get_context("spawn"), initializer=initialize,
                             initargs=(args.parent, args.out, args.stage, args.temperature)) as pool:
        rows = list(pool.map(evaluate, range(DEV_START, DEV_START + DEALS)))
    sampled = DEALS if args.temperature == .3 else SAMPLED
    games = (DEALS + sampled) * 2 * len(OPPONENTS) * len(SEEDS) * len(rows[0]["rows"][str(SEEDS[0])])
    stats = dict(games=games, seconds=perf_counter()-start,
                 peak_mb=max(r["peak_mb"] or 0 for r in rows))
    summary = summarize(rows, previous)
    report = dict(temperature=args.temperature, stats=stats, summary=summary, rows=rows)
    (args.out / f"dev-{args.stage}.json").write_text(json.dumps(report, indent=2))
    print(stats)
    for name, metrics in summary.items():
        print(name, metrics["combined"])


if __name__ == "__main__":
    main()
