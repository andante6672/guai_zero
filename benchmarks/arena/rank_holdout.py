"""Compare the final rank-sum checkpoint with its frozen parent against H1 and H2."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
from multiprocessing import get_context
from pathlib import Path

from benchmarks.arena import h1_pool
from benchmarks.training.actor_critic_pilot import GAMES


def load_round(root, starts):
    models, groups, used = {}, {}, set()
    history = None
    for group in ("main", "confirm"):
        run = json.loads((root / f"single-{group}/metrics.json").read_text())
        seeds = list(run["weights"])
        if (not run.get("rank_sum") or len(seeds) != 2 or models.keys() & set(seeds)
                or history is not None and history != run["history"]):
            raise ValueError("Expected separate rank-sum groups with a common history")
        groups[group] = seeds
        history = run["history"]
        used.update(run["prior_deals"])
        for start in run["eval_starts"]:
            used.update(range(start, start + 48))
        for seed in seeds:
            initial, final = run["initial"][seed], run["weights"][seed]
            batches = run["training"][seed]
            key = "split_cost" if run.get("split_cost") else "rank_sum"
            if not batches or final != {**initial, key: batches[-1]["weight"]}:
                raise ValueError("Expected frozen parent and final trained coefficient")
            start = run["train_start"]
            used.update(range(start, start + len(batches) * GAMES))
            models[seed] = (Path(run["parent"]) / f"actor-{seed}.pt", dict(control=initial, actor=final))
    deals = {d for s in starts for d in range(s, s + 48)}
    if min(starts) < 0 or len(deals) != 96 or deals & used:
        raise ValueError("Expected two fresh, disjoint holdout blocks")
    return models, groups, history


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--starts", type=int, nargs=2, required=True, metavar=("H1", "H2"))
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    models, groups, history = load_round(args.root, args.starts)
    out = args.root / "holdout"
    out.mkdir(exist_ok=False)
    report = dict(groups=groups, starts=args.starts)
    with ProcessPoolExecutor(args.workers, mp_context=get_context("spawn"), initializer=h1_pool.setup,
                             initargs=(models, history)) as pool:
        for name, start in zip(("h1", "h2"), args.starts):
            match = partial(h1_pool.evaluate, opponents=(name,), variant="actor")
            rows = list(pool.map(match, range(start, start + 48)))
            (out / f"pairs-{start}.json").write_text(json.dumps(rows) + "\n")
            report[name] = h1_pool.summarize(rows, list(models), variant="actor")
            print(name, report[name]["combined"], flush=True)
    (out / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
