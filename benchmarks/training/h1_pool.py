"""Paired section 67 trials with a matched training budget."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from multiprocessing import get_context
from pathlib import Path

from benchmarks.training import singleton_pilot as pilot


def prepare(args):
    variant = "reset" if getattr(args, "reset_adam", False) else "mixed"
    if getattr(args, "residual", False):
        variant = "residual"
    if getattr(args, "same_deal", False):
        variant = "paired"
    starts = [args.eval_start + i * 198 for i in range(4)]
    runs = []
    used = set()
    training = set()
    seeds = set()
    for index, group in enumerate(("main", "confirm")):
        source = args.singleton / f"single-{group}"
        previous = json.loads((source / "metrics.json").read_text())
        group_seeds = list(map(int, previous["weights"]))
        if len(group_seeds) != 2 or seeds.intersection(group_seeds):
            raise ValueError("Expected two distinct seeds per group")
        seeds.update(group_seeds)
        for mode in ("control", variant):
            run = argparse.Namespace(continue_from=source, out=args.out / f"{mode}-{group}",
                                     history=Path(previous["history"]), seeds=group_seeds,
                                     train_start=args.train_start + index * 8 * pilot.arena.GAMES,
                                     split_singletons=False, learn_pass=False, h1_pool=mode == "mixed",
                                     reset_adam=mode == "reset", same_deal=mode == "paired",
                                     residual=mode == "residual" or variant == "paired")
            pilot.configure_round(run, starts)
            if any(len(log) != 4 for log in run.updates.values()) or run.rounds != 8:
                raise ValueError("Expected the frozen fourth-batch singleton parent")
            used.update(run.prior_deals)
            runs.append(run)
        training.update(range(run.train_start, run.train_start + run.rounds * pilot.arena.GAMES))
    if runs[0].history.resolve() != runs[-1].history.resolve():
        raise ValueError("Both groups must use the same historical opponent")
    evaluation = {d for s in starts for d in range(s, s+48)}
    if min(args.train_start, args.eval_start) < 0 or used & (training | evaluation) or training & evaluation:
        raise ValueError("Expected fresh nonnegative and disjoint deal blocks")
    return runs, starts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--singleton", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--train-start", type=int, required=True)
    parser.add_argument("--eval-start", type=int, required=True)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--reset-adam", action="store_true",
                       help="Compare fresh Adam against restored Adam using the original opponent pool")
    modes.add_argument("--residual", action="store_true",
                       help="Freeze the singleton parent and train a zero-initialized action readout")
    modes.add_argument("--same-deal", action="store_true",
                       help="Train two action readouts, reusing each positive deal for the paired arm only")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    runs, starts = prepare(args)
    for run in runs:
        path = run.out / "metrics.json"
        if path.exists() and json.loads(path.read_text())["eval_starts"] != starts:
            parser.error("Use a new output directory when changing evaluation deals")
        run.out.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(args.workers, mp_context=get_context("spawn")) as pool:
        jobs = [(run, {s: pool.submit(pilot.fit, run, s) for s in run.seeds}) for run in runs]
        for run, futures in jobs:
            logs = {s: f.result() for s, f in futures.items()}
            report = dict(parent=str(run.parent), history=str(run.history), train_start=run.train_start,
                          eval_starts=starts, training=logs, sigma=pilot.SIGMA, step=pilot.STEP,
                          continued_from=str(run.continue_from), prior_deals=run.prior_deals,
                          prior_updates=run.updates, initial=run.initial, h1_pool=run.h1_pool,
                          weights={s: log[-1]["weight"] for s, log in logs.items()})
            if run.reset_adam:
                report["reset_adam"] = True
            if run.same_deal:
                report["same_deal"] = True
            if run.residual:
                report["residual"] = True
                report["weights"] = {s: dict(singleton=run.initial[s], residual=log[-1]["weight"])
                                     for s, log in logs.items()}
            (run.out / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
            print(run.out, "saved action readouts" if run.residual else report["weights"], flush=True)


if __name__ == "__main__":
    main()
