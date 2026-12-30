"""Compare same-deal and different-deal gradient estimates at the recorded readout weights."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch

from benchmarks.training.actor_critic_pilot import greedy, opponents
from benchmarks.training.parameter_pilot import PAIRS, SIGMA, loss_gradient, play
from benchmarks.training.singleton_pilot import SingletonPolicy
from guai_zero.game import GamePlay
from guai_zero.network import load_checkpoint


def estimates(noise, scores):
    # For every direction: X+, X-, Y+, Y-. Each estimate uses 64 games.
    def gradient(a, b):
        return loss_gradient(noise, scores[:, [a, b]]).flatten()

    original, swapped = gradient(0, 3), gradient(2, 1)
    x, y = gradient(0, 1), gradient(2, 3)
    return original, swapped, x, y


def probe(task):
    folder, seed, index = task
    torch.set_num_threads(1)
    run = json.loads((folder / "metrics.json").read_text())
    log = run["training"][seed]
    batch = log[index]
    path = Path(run["parent"]) / f"actor-{seed}.pt"
    model = load_checkpoint(path)
    weight = run["initial"][seed]
    actor = SingletonPolicy(model, weight)
    rivals = opponents(argparse.Namespace(parent=path, history=Path(run["history"])))
    rivals["parent"] = greedy(SingletonPolicy(model, weight))
    center = torch.tensor(log[index-1]["weight"]) if index else torch.zeros(model.hidden)
    rng = np.random.default_rng([int(seed), batch["batch"]-1])
    rng.permutation(PAIRS)
    noise = torch.from_numpy(rng.standard_normal((model.hidden, PAIRS)).astype(np.float32).T.copy()).unsqueeze(-1)
    scores = torch.empty(PAIRS, 4)
    for i, z in enumerate(noise):
        x, y = batch["games"][2*i:2*i+2]
        if x["team"] != y["team"] or x["opponent"] != y["opponent"]:
            raise ValueError("Both signs must face the same opponent on the same team")
        scores[i, 0], scores[i, 3] = x["reward"], y["reward"]
        for col, game, sign in ((1, x, -1), (2, y, 1)):
            actor.residual = center + sign * SIGMA * z[:, 0]
            reward, _ = play(GamePlay(), actor, rivals[game["opponent"]], game["team"], game["deal"])
            scores[i, col] = reward
    original, swapped, gx, gy = estimates(noise, scores)
    if not torch.equal(original, torch.tensor(batch["gradient"])):
        raise ValueError("Could not reproduce training gradient")
    return dict(seed=seed, batch=batch["batch"], scores=scores.tolist(),
                different=float((original-swapped).square().sum()), same=float((gx-gy).square().sum()),
                same_cosine=float(torch.cosine_similarity(gx, gy, dim=0)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    tasks = []
    for group in ("main", "confirm"):
        folder = args.root / f"residual-{group}"
        data = json.loads((folder / "metrics.json").read_text())
        tasks.extend((folder, seed, i) for seed, log in data["training"].items() for i in range(len(log)))
    with ProcessPoolExecutor(args.workers, mp_context=get_context("spawn")) as pool:
        rows = list(pool.map(probe, tasks))
    stats = dict(gap_ratio=sum(r["same"] for r in rows) / sum(r["different"] for r in rows),
                 mean_cosine=float(np.mean([r["same_cosine"] for r in rows])),
                 positive=sum(r["same_cosine"] > 0 for r in rows))
    (args.root / "pair-check.json").write_text(json.dumps(dict(stats=stats, batches=rows), indent=2) + "\n")
    print(stats)


if __name__ == "__main__":
    main()
