"""Fit PCA on one half of section 95 training deals and evaluate on the other half."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch

from benchmarks.diagnostics import residual_cross as cross, residual_stability as study
from benchmarks.training.actor_critic_pilot import greedy
from benchmarks.training.parameter_pilot import PAIRS, SIGMA, loss_gradient, play
from benchmarks.training.singleton_pilot import SingletonPolicy
from guai_zero.encoder.features import action_features, observation_features
from guai_zero.game import GamePlay

DIMS = (4, 8, 16)


def principal_axes(x):
    x = x.double()
    x = x - x.mean(0)
    values, axes = torch.linalg.eigh(x.T @ x)
    return axes.flip(1).float(), (values.flip(0).cumsum(0) / values.sum()).tolist()


@torch.inference_mode()
def fit(job):
    seed, fold, _, games = job
    net, weight, rivals = cross.players[seed]
    if net.reveal or net.uses_remaining_hand:
        raise ValueError("Expected section 67 hidden network")
    parent = SingletonPolicy(net, weight)
    features = []

    def record(obs, moves):
        state = net.state_embedding(torch.from_numpy(observation_features(obs)[None]))
        actions = net.action_embedding(torch.from_numpy(action_features(moves)))
        x = state * actions
        features.append(torch.nn.functional.normalize(x - x.mean(0), dim=-1))
        return parent(obs, moves)

    for g in games:
        play(GamePlay(), record, rivals[g["opponent"]], g["team"], g["deal"])
    axes, explained = principal_axes(torch.cat(features))
    return dict(seed=seed, fold=fold, decisions=len(features), candidates=sum(map(len, features)),
                axes=axes[:, :max(DIMS)].tolist(), variance={d: explained[d-1] for d in DIMS})


def estimate(job):
    basis, games, block, step = job
    seed = basis["seed"]
    model, base, rivals = cross.players[seed]
    # Project the original 128-dimensional Gaussian draws, keeping the same schedules.
    if block == 0:
        rng = np.random.default_rng([int(seed), 4])
        rng.permutation(PAIRS)
        z = rng.standard_normal((model.hidden, PAIRS)).T
    else:
        z = np.random.default_rng([int(seed), 95, block]).standard_normal((PAIRS, model.hidden))
    axes = torch.tensor(basis["axes"])
    draws = torch.tensor(z, dtype=torch.float32) @ axes
    results = {}
    for d in DIMS:
        noise = (draws[:, :d] @ axes[:, :d].T).contiguous()
        scores = torch.empty(PAIRS, 2)
        for i, g in enumerate(games):
            for j, sign in enumerate((1, -1)):
                actor = SingletonPolicy(model, base, residual=sign * SIGMA * noise[i])
                scores[i, j], _ = play(GamePlay(), actor, rivals[g["opponent"]], g["team"], g["deal"])
        gradient = loss_gradient(noise.unsqueeze(-1), scores).flatten()
        delta = study.raw.matched_update(dict(gradient=gradient.tolist(), step=step), cross.FRACTION)
        results[d] = dict(delta=delta, gradient=gradient.tolist(), scores=scores.tolist())
    return results


def evaluate(job):
    row, deltas = job
    model, base, rivals = cross.players[row["seed"]]
    policies = {k: greedy(SingletonPolicy(model, base, residual=w)) for k, w in deltas.items()}
    matches = cross.play_matches(row["deal"], row["opponent"], policies, rivals)
    for name, pair in matches.items():
        for side, game in enumerate(pair):
            saved = row["matches"][name][side]
            game["zero"] = saved["zero"]
            for i in range(2):
                game[f"128/{i}"] = saved[f"32/{i}"]
    return dict(row, matches=matches)


def summarize(rows, fixed=False):
    dims = (*DIMS, 128)
    keys = ["zero"] + [f"{d}/{i}" for d in dims for i in range(2)]
    scores, interval = cross.paired_scores(rows, fixed, keys)
    means = scores[1:].reshape(len(dims), 2, -1).mean(1)
    return {d: dict(gain=interval(x-scores[0]), vs128=interval(x-means[-1])) for d, x in zip(dims, means)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    meta = json.loads((args.source / "metrics.json").read_text())
    models, groups, history, saved, updates, jobs = study.prepare(Path(meta["source"]))
    rows = json.loads((args.source / "games.json").read_text())
    for a, b in zip(saved, rows, strict=True):
        if any(a[k] != b[k] for k in ("deal", "opponent", "seed", "source")):
            raise ValueError("Mismatched section 95 validation schedule")
    schedules = [j for j in jobs if j[2] == 1]
    args.out.mkdir(parents=True, exist_ok=False)
    with ProcessPoolExecutor(args.workers, mp_context=get_context("spawn"), initializer=cross.setup,
                             initargs=(models, history)) as pool:
        bases = list(pool.map(fit, schedules))
        (args.out / "bases.json").write_text(json.dumps(bases))
        print("PCA fitted", [b["variance"] for b in bases], flush=True)
        tasks = [(b, job[3], block, updates[b["seed"]][b["fold"]]["step"])
                 for b, job in zip(bases, schedules) for block in study.LANES]
        trials = list(pool.map(estimate, tasks))
        deltas = {}
        for b, first, second in zip(bases, trials[::2], trials[1::2]):
            deltas[b["seed"], b["fold"]] = {f"{d}/{i}": t[d]["delta"]
                                             for d in DIMS for i, t in enumerate((first, second))}
            b["trials"] = [first, second]
        (args.out / "samples.json").write_text(json.dumps(bases))
        print("Projected gradients ready", flush=True)
        games = list(pool.map(evaluate, [(r, deltas[r["seed"], r["source"]]) for r in rows]))
    (args.out / "games.json").write_text(json.dumps(games))
    report = dict(source=str(args.source), groups=groups)
    for label, seeds in {"combined": list(models), **groups, **{s: [s] for s in models}}.items():
        selected = [r for r in games if r["seed"] in seeds]
        report[label] = dict(pool=summarize(selected), h0=summarize(selected, fixed=True))
    (args.out / "metrics.json").write_text(json.dumps(report, indent=2))
    print(report["combined"])


if __name__ == "__main__":
    main()
