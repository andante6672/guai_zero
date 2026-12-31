"""Compare norm-matched negative gradients with saved section 93 Adam and zero games."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from multiprocessing import get_context
from pathlib import Path

import torch

from benchmarks.arena.h1_pool import load_runs
from benchmarks.diagnostics import residual_cross as cross
from benchmarks.training.actor_critic_pilot import greedy
from benchmarks.training.singleton_pilot import SingletonPolicy


def matched_update(update, fraction):
    g = torch.tensor(update["gradient"], dtype=torch.float64)
    adam = torch.tensor(update["step"], dtype=torch.float64) * fraction
    if (g.ndim != 1 or g.shape != adam.shape or not torch.isfinite(g).all()
            or not torch.isfinite(adam).all() or g.norm() == 0 or adam.norm() == 0):
        raise ValueError("Expected finite nonzero gradient and Adam step of matching size")
    return (-g * (adam.norm() / g.norm())).float().tolist()


def prepare(source):
    report = json.loads((source / "metrics.json").read_text())
    updates = json.loads((source / "updates.json").read_text())
    rows = json.loads((source / "games.json").read_text())
    root = Path(report["root"])
    models, groups, history, starts = load_runs(root, "paired")
    if report["groups"] != groups or report["fraction"] != cross.FRACTION:
        raise ValueError("Expected the section 93 groups and step fraction")
    deltas = {u["seed"]: {fold: matched_update(u[fold], report["fraction"]) for fold in ("A", "B")}
              for u in updates}
    if len(updates) != len(models) or deltas.keys() != models.keys():
        raise ValueError("Expected one saved update per seed and fold")

    # Check each saved match against the opposite half before reusing either margin.
    expected = {}
    excluded = {d for s in starts for d in range(s, s+48)}
    for group, seeds in groups.items():
        run = json.loads((root / f"paired-{group}/metrics.json").read_text())
        for seed in seeds:
            games = run["training"][seed][0]["games"][::2]
            for i, game in enumerate(games):
                for fold, offset in (("A", cross.PAIRS), ("B", 0)):
                    deal = run["train_start"] + i + offset
                    expected[seed, deal] = (fold, game["opponent"])
    for row in rows:
        deal, opponent = row["deal"], row["opponent"]
        if (deal in excluded or expected.pop((row["seed"], deal), None) != (row["source"], opponent)
                or set(row["matches"]) != {opponent, "rule"}
                or any(len(pair) != 2 for pair in row["matches"].values())):
            raise ValueError("Mismatched saved cross-validation game")
    if expected:
        raise ValueError("Incomplete saved cross-validation games")
    return models, groups, history, rows, deltas


def evaluate(job):
    row, delta = job
    model, base, rivals = cross.players[row["seed"]]
    actor = greedy(SingletonPolicy(model, base, residual=delta))
    matches = cross.play_matches(row["deal"], row["opponent"], {"raw": actor}, rivals)
    for name, pair in matches.items():
        for side, game in enumerate(pair):
            saved = row["matches"][name][side]
            game.update(zero=saved["zero"], adam=saved["forward"])
    return dict(row, matches=matches)


def summarize(rows, fixed=False):
    (zero, adam, raw), interval = cross.paired_scores(rows, fixed, ("zero", "adam", "raw"))
    return dict(deals=len(zero), zero=float(zero.mean()), adam=float(adam.mean()), raw=float(raw.mean()),
                adam_minus_zero=interval(adam-zero), raw_minus_zero=interval(raw-zero),
                raw_minus_adam=interval(raw-adam))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    models, groups, history, saved, deltas = prepare(args.source)
    args.out.mkdir(parents=True, exist_ok=False)
    jobs = [(r, deltas[r["seed"]][r["source"]]) for r in saved]
    with ProcessPoolExecutor(args.workers, mp_context=get_context("spawn"), initializer=cross.setup,
                             initargs=(models, history)) as pool:
        rows = list(pool.map(evaluate, jobs))
    (args.out / "games.json").write_text(json.dumps(rows) + "\n")
    (args.out / "deltas.json").write_text(json.dumps(deltas, indent=2) + "\n")
    subsets = {"combined": rows, "A_to_B": [r for r in rows if r["source"] == "A"],
               "B_to_A": [r for r in rows if r["source"] == "B"]}
    for label, seeds in {**groups, **{s: [s] for s in models}}.items():
        subsets[label] = [r for r in rows if r["seed"] in seeds]
    report = dict(source=str(args.source), fraction=cross.FRACTION, groups=groups)
    for label, subset in subsets.items():
        report[label] = dict(pool=summarize(subset), h0=summarize(subset, fixed=True))
    (args.out / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report["combined"])


if __name__ == "__main__":
    main()
