"""Short paired policy updates with frozen critics of different visibility."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
import json
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch

from guai_zero.learning.actor_critic import update
from guai_zero.network import NetEvaluator, load_checkpoint, save_checkpoint
from guai_zero.learning.team_critic import MODES
from benchmarks.training.actor_critic_pilot import GAMES, LEARNING_RATE, ROUNDS, SEEDS, opponents, run_arena
from benchmarks.diagnostics.team_critic_probe import BLOCKS, collect, load_critic
from benchmarks.training.parameter_pilot import promotion_checks


def validate(args, starts):
    used = set(range(args.train_start, args.train_start + ROUNDS * GAMES))
    if min(args.train_start, *starts) < 0 or args.out.resolve() == args.parents.resolve():
        raise ValueError("Use nonnegative deals and a separate output directory")
    for start in starts:
        deals = range(start, start + 48)
        if used.intersection(deals):
            raise ValueError("Evaluation overlaps training or another evaluation")
        used.update(deals)
    for seed in SEEDS:
        folder = args.probes / f"probe-{seed}"
        meta = json.loads((folder / "metrics.json").read_text())
        if (meta["seed"] != seed or Path(meta["history"]).resolve() != args.history.resolve()
                or Path(meta["parent"]).resolve() != (args.parents / f"actor-{seed}.pt").resolve()):
            raise ValueError("Critic was trained with different parents, history or seed")
        records = json.loads((folder / "deals.json").read_text())
        for split in ("train", "test"):
            deals = {r["seed"] for batch in records[split] for r in batch}
            if len(deals) != BLOCKS * GAMES or used.intersection(deals):
                raise ValueError("Incomplete or overlapping probe deals")
            used.update(deals)


def fit(args, mode, seed):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    parent = args.parents / f"actor-{seed}.pt"
    others = opponents(argparse.Namespace(parent=parent, history=args.history))
    critic = load_critic(args.probes / f"probe-{seed}", mode)
    models = {name: load_checkpoint(parent) for name in ("actor", "control")}
    opts = {k: torch.optim.AdamW(net.parameters(), lr=LEARNING_RATE) for k, net in models.items()}
    log = []
    for batch in range(ROUNDS):
        rows, states, base, records = collect(NetEvaluator(models["actor"]), others,
                                              args.train_start + batch * GAMES, seed, 2 * BLOCKS + batch)
        baseline = base + critic.predict(states)
        metrics = {k: update(net, opts[k], rows, value_only=k == "control", policy_baselines=baseline)
                   for k, net in models.items()}
        log.append(dict(batch=batch + 1, decisions=len(rows), deals=records, **metrics))
    for name, net in models.items():
        save_checkpoint(args.out / mode / f"{name}-{seed}.pt", net)
    print(mode, seed, sum(row["decisions"] for row in log), flush=True)
    return log


def paired(results):
    """Cluster seats, opponents and training seeds by deal before resampling."""
    reference = results["self"]
    for rows in results.values():
        if [r["seed"] for r in rows] != [r["seed"] for r in reference]:
            raise ValueError("Unpaired evaluation deals")
    draws = np.random.default_rng(907).integers(len(reference), size=(10000, len(reference)))

    def scores(rows, opp):
        keys = [f"actor-{s}/parent-{s}" if opp == "parent" else f"actor-{s}/{opp}" for s in SEEDS]
        return np.mean([[r["matches"][key] for key in keys] for r in rows], axis=(1, 2))

    def metric(x):
        lo, hi = np.percentile(x[draws].mean(1), [2.5, 97.5])
        return [round(float(v), 4) for v in (x.mean(), lo, hi)]

    report = {}
    for a, b in combinations(MODES, 2):
        delta = {opp: scores(results[b], opp) - scores(results[a], opp)
                 for opp in ("rule", "history", "parent")}
        report[f"{b}_vs_{a}"] = dict(pool=metric((delta["rule"] + delta["history"]) / 2),
                                     rule=metric(delta["rule"]), history=metric(delta["history"]),
                                     parent=metric(delta["parent"]))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("parents", "history", "probes", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--train-start", type=int, required=True)
    parser.add_argument("--eval-start", type=int, required=True)
    args = parser.parse_args()
    starts = (args.eval_start, args.eval_start + 200)
    validate(args, starts)
    for mode in MODES:
        (args.out / mode).mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(4, mp_context=get_context("spawn")) as pool:
        jobs = {(m, s): pool.submit(fit, args, m, s) for m in MODES for s in SEEDS}
        logs = {key: job.result() for key, job in jobs.items()}
    for seed in SEEDS:
        if any(logs[m, seed][0]["deals"] != logs["self", seed][0]["deals"] for m in MODES):
            raise ValueError("First batch should match across visibility modes")
    results = {}
    for mode in MODES:
        arena = argparse.Namespace(continue_from=args.parents, history=args.history,
                                   seeds=SEEDS, out=args.out / mode)
        report = run_arena(arena, starts)
        report.update(checks=promotion_checks(report), training={s: logs[mode, s] for s in SEEDS},
                      mode=mode, eval_starts=starts, train_start=args.train_start,
                      parents=str(args.parents), history=str(args.history), probes=str(args.probes))
        (arena.out / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
        results[mode] = [r for start in starts
                         for r in json.loads((arena.out / f"pairs-{start}.json").read_text())]
        print(mode, report["combined"]["combined"], flush=True)
    comparison = paired(results)
    (args.out / "comparison.json").write_text(json.dumps(comparison, indent=2) + "\n")
    print(comparison)


if __name__ == "__main__":
    main()
