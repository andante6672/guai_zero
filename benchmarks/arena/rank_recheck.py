"""Repeat a frozen rank-sum evaluation once and retain the original blocks."""
from argparse import ArgumentParser, Namespace
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
from multiprocessing import get_context
from pathlib import Path

from benchmarks.training import singleton_pilot as pilot


def summarize(blocks, seeds):
    result = dict(first=pilot.arena.summarize(blocks[0], seeds),
                  second=pilot.arena.summarize(blocks[1], seeds),
                  combined=pilot.arena.summarize(blocks[0] + blocks[1], seeds))
    result["checks"] = pilot.promotion_checks(result)
    return result


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--starts", type=int, required=True, nargs=4)
    parser.add_argument("--holdout", type=int, required=True, nargs=2)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    runs = {}
    seen = {i + s for i in range(48) for s in args.holdout}
    for name in ("main", "confirm"):
        path = args.root / f"single-{name}"
        r = json.loads((path / "metrics.json").read_text())
        if not r.get("rank_sum"):
            raise ValueError("Expected a frozen rank-sum round")
        seen.update(r["prior_deals"])
        seen.update(g["deal"] for log in r["training"].values() for b in log for g in b["games"])
        old = [json.loads((path / f"pairs-{s}.json").read_text()) for s in r["eval_starts"]]
        for s, block in zip(r["eval_starts"], old):
            if [row["seed"] for row in block] != list(range(s, s+48)):
                raise ValueError("Incomplete original block")
            seen.update(range(s, s+48))
        runs[name] = r, old
    fresh = {s+i for s in args.starts for i in range(48)}
    if min(args.starts) < 0 or len(fresh) != 192 or fresh & seen:
        raise ValueError("Use four new disjoint blocks")
    out = args.root / "recheck"
    out.mkdir(exist_ok=False)
    (out / "starts.json").write_text(json.dumps(args.starts))
    report = {}
    for index, (name, (r, old)) in enumerate(runs.items()):
        starts = args.starts[2*index:2*index+2]
        seeds = list(map(int, r["weights"]))
        config = Namespace(parent=Path(r["parent"]), history=Path(r["history"]), seeds=seeds,
                           initial={s: r["initial"][str(s)] for s in seeds})
        weights = {s: r["weights"][str(s)] for s in seeds}
        blocks = []
        with ProcessPoolExecutor(args.workers, mp_context=get_context("spawn"), initializer=pilot.init_arena,
                                 initargs=(config, weights)) as pool:
            for start in starts:
                rows = list(pool.map(partial(pilot.arena.evaluate, seeds=seeds), range(start, start+48)))
                (out / f"pairs-{start}.json").write_text(json.dumps(rows) + "\n")
                blocks.append(rows)
        result = summarize(blocks, seeds)
        pooled = summarize([old[0]+old[1], blocks[0]+blocks[1]], seeds)
        report[name] = dict(starts=starts, independent=result, pooled=pooled)
        print(name, result["combined"]["combined"], result["checks"], pooled["checks"], flush=True)
    (out / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
