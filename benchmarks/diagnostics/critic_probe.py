"""Fit an independent, observation-only residual critic and test frozen policy gradients."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import json
from multiprocessing import get_context
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn

from guai_zero.learning.actor_critic import opponent_baselines, sample_game
from guai_zero.encoder.features import N_FACES, N_SEATS, STATE_DIM, observation_features
from guai_zero.game import GamePlay, Observation
from guai_zero.network import NetEvaluator, load_checkpoint
from benchmarks.training.actor_critic_pilot import GAMES, OPPONENTS, opponents
from benchmarks.diagnostics.gradient_probe import weighted_gradients
from benchmarks.arena.teacher_arena import ArenaEngine

FIT_START = 44004
TEST_START = 46200
BLOCKS = 32
STRIDE = 66
EPOCHS = 6


def features(obs):
    """Re-index public seats relative to the actor and omit five empty hand slots."""
    if not isinstance(obs, Observation) or obs.player != obs.curr_player:
        raise ValueError("Critic requires the acting player's observation")
    seat = obs.player
    last = obs.last_non_pass_player
    relative = replace(obs, player=0, curr_player=0, sizes=obs.sizes[seat:] + obs.sizes[:seat],
                       last_non_pass_player=(last - seat) % N_SEATS if last >= 0 else -1,
                       finish_order=tuple((p - seat) % N_SEATS for p in obs.finish_order))
    state = observation_features(relative)
    return np.concatenate([state[:N_FACES], state[N_SEATS*N_FACES:]])


def critic():
    # The difference of a return and its opponent baseline can exceed one.
    return nn.Sequential(nn.Linear(STATE_DIM - (N_SEATS-1)*N_FACES, 64), nn.ReLU(),
                         nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 1))


def predict(model, rows):
    x = torch.from_numpy(np.stack([features(row.position) for row in rows]))
    with torch.inference_mode():
        return model(x).squeeze(1).numpy()


def init_worker(args, checkpoint):
    global actor, others, estimator
    torch.set_num_threads(1)
    actor = NetEvaluator(load_checkpoint(args.parent))
    others = opponents(args)
    if checkpoint:
        estimator = critic()
        estimator.load_state_dict(torch.load(checkpoint, weights_only=True))
        estimator.eval()


def collect(start):
    samples, records = [], []
    slots = np.random.default_rng(907).permutation(GAMES)
    labels = slots // 2 % len(OPPONENTS)
    for i, slot in enumerate(slots):
        seed = start + i
        team = int(slot % 2)
        name = OPPONENTS[labels[i]]
        env = GamePlay()
        env.engine = ArenaEngine()
        rows = sample_game(env, actor, others[name], seed=seed, team=team,
                           rng=np.random.default_rng([137, seed, 0]))
        samples.extend(rows)
        records.append(dict(seed=seed, team=team, opponent=name, decisions=len(rows),
                            reward=env.cur_state.value(team), plies=len(env.history)))
        env.engine.moves.cache_clear()
    rewards = np.array([r["reward"] for r in records])
    targets = np.repeat(rewards - opponent_baselines(rewards, labels), [r["decisions"] for r in records])
    return samples, targets, records


def train_batch(start):
    samples, y, records = collect(start)
    return np.stack([features(s.position) for s in samples]), y.astype(np.float32), records


def evaluate(start):
    rows, y, records = collect(start)
    errors = np.column_stack([y, y - predict(estimator, rows)])
    gradients = weighted_gradients(actor.model, rows, errors, GAMES)
    return gradients, (errors ** 2).sum(0), records


def fit(x, y):
    torch.manual_seed(907)
    model = critic()
    opt = torch.optim.AdamW(model.parameters(), lr=0.001)
    log = []
    for _ in range(EPOCHS):
        for idx in torch.randperm(len(y)).split(512):
            loss = (model(x[idx]).squeeze(1) - y[idx]).square().mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        with torch.no_grad():
            log.append((model(x).squeeze(1) - y).square().mean().item())
    if not np.isfinite(log).all():
        raise ValueError("Nonfinite residual fit")
    return model.eval(), log


def metrics(grams, squared, counts):
    n = len(counts)
    variance = (grams.trace(axis1=1, axis2=2) - grams.sum((1, 2)) / n) / (n - 1)
    mse = squared.sum(0) / counts.sum()
    return np.array([*mse, mse[1] / mse[0], *variance, variance[1] / variance[0]])


def summarize(grams, squared, counts):
    n = len(counts)
    result = metrics(grams, squared, counts)
    halves = [metrics(grams[:, s, s], squared[s], counts[s]) for s in (slice(None, n//2), slice(n//2, None))]
    omit = []
    for i in range(n):
        keep = np.arange(n) != i
        omit.append(metrics(grams[:, keep][:, :, keep], squared[keep], counts[keep]))
    radius = 1.96 * np.std(omit, axis=0) * np.sqrt(n - 1)
    keys = ("mse", "residual_mse", "mse_ratio", "variance", "residual_variance", "variance_ratio")
    return dict(combined={k: [v, v-r, v+r] for k, v, r in zip(keys, result, radius)},
                halves=[dict(zip(keys, half)) for half in halves])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("parent", "history", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    checkpoint = args.out / "residual.pt"

    def run(fn, start, path=None):
        with ProcessPoolExecutor(4, mp_context=get_context("spawn"), initializer=init_worker,
                                 initargs=(args, path)) as pool:
            results = []
            for row in pool.map(fn, [start + STRIDE*i for i in range(BLOCKS)]):
                results.append(row)
                if len(results) % 8 == 0:
                    print(fn.__name__, len(results), flush=True)
        return zip(*results)

    t0 = perf_counter()
    x, y, train = run(train_batch, FIT_START)
    t1 = perf_counter()
    model, log = fit(torch.from_numpy(np.concatenate(x)), torch.from_numpy(np.concatenate(y)))
    torch.save(model.state_dict(), checkpoint)
    del x, y
    t2 = perf_counter()
    grads, squared, test = run(evaluate, TEST_START, checkpoint)
    counts = np.array([sum(r["decisions"] for r in batch) for batch in test])
    matrix = np.stack(grads, axis=1).astype(np.float64)
    grams = matrix @ matrix.transpose(0, 2, 1)
    report = summarize(grams, np.array(squared), counts)
    report.update(train_mse=log, collect_seconds=t1-t0, fit_seconds=t2-t1, test_seconds=perf_counter()-t2)
    np.savez(args.out / "stats.npz", grams=grams, squared=squared, counts=counts)
    (args.out / "deals.json").write_text(json.dumps(dict(train=train, test=test)) + "\n")
    (args.out / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report)


if __name__ == "__main__":
    main()
