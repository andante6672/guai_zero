"""Repeat section 93's fixed deals with independent Gaussian directions."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
import json
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch

from benchmarks.diagnostics import residual_cross as cross, residual_gradient as raw
from benchmarks.training.actor_critic_pilot import greedy
from benchmarks.training.parameter_pilot import PAIRS, SIGMA, loss_gradient, play
from benchmarks.training.singleton_pilot import SingletonPolicy
from guai_zero.game import GamePlay

SIZES = (1, 2, 4)  # Each block has 32 directions, one for each fixed deal.
LANES = (0, 4)


def agreement(gradients, size):
    """Average cosine over all pairs of disjoint, equally sized block subsets."""
    means = []
    for indices in combinations(range(len(gradients)), size):
        g = np.mean(gradients[list(indices)], axis=0)
        norm = np.linalg.norm(g)
        if not np.isfinite(norm) or not norm:
            raise ValueError("Undefined gradient direction")
        means.append((set(indices), g / norm))
    values = [float(x @ y) for (a, x), (b, y) in combinations(means, 2) if a.isdisjoint(b)]
    return float(np.mean(values))


def directions(blocks, step):
    gradients = np.asarray(blocks, dtype=np.float64)
    cosines = {str(n*PAIRS): agreement(gradients, n) for n in SIZES}
    deltas = {}
    # Average unnormalized gradients first. Match the saved Adam length only once.
    for lane, start in enumerate(LANES):
        for n in SIZES:
            g = gradients[start:start+n].mean(0)
            deltas[f"{n*PAIRS}/{lane}"] = raw.matched_update(dict(gradient=g, step=step), cross.FRACTION)
    return cosines, deltas


def resample(job):
    seed, fold, block, schedule = job
    model, base, rivals = cross.players[seed]
    # As in section 93, the A and B schedules use matching directions within a seed.
    rng = np.random.default_rng([int(seed), 95, block])
    noise = torch.tensor(rng.standard_normal((PAIRS, model.hidden, 1)), dtype=torch.float32)
    scores = torch.empty(PAIRS, 2)
    for i, game in enumerate(schedule):
        for j, sign in enumerate((1, -1)):
            policy = SingletonPolicy(model, base, residual=sign * SIGMA * noise[i, :, 0])
            scores[i, j], _ = play(GamePlay(), policy, rivals[game["opponent"]], game["team"], game["deal"])
    return dict(seed=seed, fold=fold, block=block, scores=scores.tolist(),
                gradient=loss_gradient(noise, scores).flatten().tolist())


def evaluate(job):
    row, deltas = job
    model, base, rivals = cross.players[row["seed"]]
    team = {k: greedy(SingletonPolicy(model, base, residual=w)) for k, w in deltas.items() if k != "32/0"}
    matches = cross.play_matches(row["deal"], row["opponent"], team, rivals)
    for name, pair in matches.items():
        for side, game in enumerate(pair):
            saved = row["matches"][name][side]
            game["zero"], game["32/0"] = saved["zero"], saved["raw"]
    return dict(row, matches=matches)


def summarize(rows, fixed=False):
    keys = ["zero"] + [f"{n*PAIRS}/{lane}" for n in SIZES for lane in range(2)]
    scores, interval = cross.paired_scores(rows, fixed, keys)
    zero = scores[0]
    lanes = scores[1:].reshape(len(SIZES), 2, -1)
    means = lanes.mean(1)
    report = dict(deals=len(zero), zero=float(zero.mean()))
    for n, values, avg in zip(SIZES, lanes, means):
        report[str(n*PAIRS)] = dict(gain=interval(avg-zero), vs32=interval(avg-means[0]),
                                    by_lane=[float((x-zero).mean()) for x in values])
    return report


def prepare(source):
    prior = Path(json.loads((source / "metrics.json").read_text())["source"])
    root = Path(json.loads((prior / "metrics.json").read_text())["root"])
    models, groups, history, original, expected = raw.prepare(prior)
    saved = json.loads((source / "games.json").read_text())
    if expected != json.loads((source / "deltas.json").read_text()):
        raise ValueError("Expected the section 94 norm-matched baseline")
    for old, row in zip(original, saved, strict=True):
        if any(old[k] != row[k] for k in ("seed", "source", "deal", "opponent")):
            raise ValueError("Mismatched cross-validation schedule")
    updates = {u["seed"]: u for u in json.loads((prior / "updates.json").read_text())}
    jobs = []
    for group, seeds in groups.items():
        run = json.loads((root / f"paired-{group}/metrics.json").read_text())
        for seed in seeds:
            a = run["training"][seed][0]["games"][::2]
            b = updates[seed]["b_positive"]
            if len(a) != PAIRS or len(b) != PAIRS or run["sigma"] != SIGMA:
                raise ValueError("Expected section 93 paired training halves")
            for i, (p, q) in enumerate(zip(a, b)):
                if (p["deal"] != run["train_start"] + i or q["deal"] != p["deal"] + PAIRS
                        or any(p[k] != q[k] for k in ("team", "opponent", "weight"))):
                    raise ValueError("Mismatched training halves")
            for fold, schedule in (("A", a), ("B", b)):
                jobs.extend((seed, fold, block, schedule) for block in range(1, 8))
    return models, groups, history, saved, updates, jobs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Section 94 output")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    models, groups, history, saved, updates, jobs = prepare(args.source)
    args.out.mkdir(parents=True, exist_ok=False)
    with ProcessPoolExecutor(args.workers, mp_context=get_context("spawn"), initializer=cross.setup,
                             initargs=(models, history)) as pool:
        trials = list(pool.map(resample, jobs))
        (args.out / "samples.json").write_text(json.dumps(trials) + "\n")
        cosines, deltas = {}, {}
        for seed in models:
            cosines[seed], deltas[seed] = {}, {}
            for fold in ("A", "B"):
                initial = updates[seed][fold]
                blocks = [initial["gradient"]] + [r["gradient"] for r in trials
                                                  if r["seed"] == seed and r["fold"] == fold]
                cosines[seed][fold], deltas[seed][fold] = directions(blocks, initial["step"])
        (args.out / "deltas.json").write_text(json.dumps(deltas) + "\n")
        mean = {str(n*PAIRS): float(np.mean([v[str(n*PAIRS)] for s in cosines.values() for v in s.values()]))
                for n in SIZES}
        print("Mean cosine", mean, flush=True)
        matches = [(r, deltas[r["seed"]][r["source"]]) for r in saved]
        rows = list(pool.map(evaluate, matches))
    (args.out / "games.json").write_text(json.dumps(rows) + "\n")
    report = dict(source=str(args.source), groups=groups, cosine=cosines, mean_cosine=mean)
    subsets = {"combined": rows, "A_to_B": [r for r in rows if r["source"] == "A"],
               "B_to_A": [r for r in rows if r["source"] == "B"]}
    for label, seeds in {**groups, **{s: [s] for s in models}}.items():
        subsets[label] = [r for r in rows if r["seed"] in seeds]
    for label, subset in subsets.items():
        report[label] = dict(pool=summarize(subset), h0=summarize(subset, fixed=True))
    (args.out / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report["combined"])


if __name__ == "__main__":
    main()
