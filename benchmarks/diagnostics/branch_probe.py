"""Compare gradients per game at matched rollout cost, keeping the hidden parent frozen."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch

from guai_zero.learning.actor_critic import opponent_baselines, sample_continuation, sample_game
from guai_zero.game import GamePlay
from guai_zero.network import NetEvaluator, load_checkpoint

from benchmarks.training.actor_critic_pilot import GAMES, OPPONENTS, opponents
from benchmarks.diagnostics.gradient_probe import weighted_gradients
from benchmarks.arena.teacher_arena import ArenaEngine

START = 40800
BLOCKS = 24
STRIDE = 66  # Keep the same leader and opponent schedule in independent batches.
METHODS = ("opponent64", "opponent128", "branch", "symmetric", "sparse")


class Trace(GamePlay):
    """Hold immutable fork points only until this deal's continuations finish."""
    def __init__(self, team):
        super().__init__()
        self.engine = ArenaEngine()
        self.team = team
        self.forks = []

    def get_legal_actions(self):
        moves = super().get_legal_actions()
        if len(moves) > 1 and self.cur_state.team() == self.team:
            self.forks.append((self.cur_state, len(self.history)))
        return moves

    def fork(self, index):
        branch = GamePlay()
        branch.engine = self.engine
        branch.cur_state, ply = self.forks[index]
        branch.history = self.history[:ply]
        return branch


def branch_weights(count, selected, reward, other):
    # Uniform sampling without replacement. Each original decision has inclusion
    # probability selected/count. Both action draws may legally be identical.
    advantage = (reward - other) * count / selected
    return [(advantage, advantage / 2), (0., -advantage / 2)]


def sparse_weights(records, advantages):
    """Keep only the same sampled decisions, retaining the original opponent baseline."""
    result = np.zeros_like(advantages)
    offset = 0
    for r in records:
        count = r["decisions"]
        for fork in r["forks"]:
            j = offset + fork["index"]
            result[j] = advantages[j] * count / len(r["forks"])
        offset += count
    return result


def init_worker(args):
    global actor, others
    torch.set_num_threads(1)
    actor = NetEvaluator(load_checkpoint(args.parent))
    others = opponents(args)


def batch(index, branch):
    slots = np.random.default_rng(907).permutation(GAMES)
    labels = slots // 2 % len(OPPONENTS)
    records, samples, paired, weights = [], [], [], []
    for i, slot in enumerate(slots):
        seed = START + index * STRIDE + i
        team = int(slot % 2)
        opponent = others[OPPONENTS[labels[i]]]
        env = Trace(team)
        rows = sample_game(env, actor, opponent, seed=seed, team=team,
                           rng=np.random.default_rng([137, seed, 0]))
        samples.extend(rows)
        assert len(env.forks) == len(rows)
        record = dict(seed=seed, team=team, opponent=OPPONENTS[labels[i]], decisions=len(rows),
                      plies=len(env.history), reward=env.cur_state.value(team), forks=[])
        records.append(record)
        if branch and rows:
            indices = np.random.default_rng([137, seed, 1]).choice(len(rows), min(2, len(rows)), replace=False)
            for j in indices.tolist():
                alt = env.fork(j)
                prefix = len(alt.history)
                other = sample_continuation(alt, actor, opponent, team=team,
                                            rng=np.random.default_rng([137, seed, 2, j]))
                old, new = rows[j], other[0]
                assert old.position == new.position and old.actions == new.actions
                paired.extend((old, new))
                weights.extend(branch_weights(len(rows), len(indices), old.value, new.value))
                record["forks"].append(dict(index=j, prefix=prefix, plies=len(alt.history)-prefix,
                                            old=int(old.policy.argmax()), new=int(new.policy.argmax()),
                                            reward=new.value))
        env.engine.moves.cache_clear()
    rewards = np.array([r["reward"] for r in records])
    counts = [r["decisions"] for r in records]
    advantages = np.repeat(rewards - opponent_baselines(rewards, labels), counts)
    if not branch:
        return records, weighted_gradients(actor.model, samples, advantages[:, None], GAMES)[0]
    control, sparse = weighted_gradients(actor.model, samples,
                                        np.column_stack((advantages, sparse_weights(records, advantages))), GAMES)
    variants = weighted_gradients(actor.model, paired, np.array(weights), GAMES)
    return records, control, np.vstack((variants, sparse))


def block(index):
    first, a, variants = batch(2 * index, True)
    second, b = batch(2 * index + 1, False)
    return (first, second), np.stack([a, (a + b) / 2, *variants])


def costs(records):
    a, b = records
    main = sum(r["plies"] for r in a)
    extra = sum(f["plies"] for r in a for f in r["forks"])
    return [main, main + sum(r["plies"] for r in b), main + extra, main + extra, main]


def statistics(grams, steps):
    """Trace of sample covariance and variance times mean cost per independent estimate."""
    n = len(steps)
    diag = np.diagonal(grams, axis1=1, axis2=2)
    variance = (diag.sum(1) - grams.sum((1, 2)) / n) / (n - 1)
    cost = steps.mean(0)
    efficiency = variance * cost
    return np.stack((cost, variance, variance / variance[1], efficiency / efficiency[0]), axis=1)


def summarize(grams, records):
    steps = np.array([costs(r) for r in records])
    n = len(records)
    full = statistics(grams, steps)
    halves = [statistics(grams[:, s, s], steps[s]) for s in (slice(None, n//2), slice(n//2, None))]
    omitted = []
    for i in range(n):
        keep = np.arange(n) != i
        omitted.append(statistics(grams[:, keep][:, :, keep], steps[keep]))
    radius = 1.96 * np.std(omitted, axis=0) * np.sqrt(n - 1)
    keys = ("plies", "variance", "ratio_to_128", "cost_ratio_to_64")
    return {name: dict(combined={key: [v, v - r, v + r] for key, v, r in zip(keys, full[i], radius[i])},
                       halves=[dict(zip(keys, h[i])) for h in halves])
            for i, name in enumerate(METHODS)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("parent", "history", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    records, vectors = [], []
    with ProcessPoolExecutor(4, mp_context=get_context("spawn"), initializer=init_worker,
                             initargs=(args,)) as pool:
        for record, grads in pool.map(block, range(BLOCKS)):
            records.append(record)
            vectors.append(grads)
            print(len(records), "/", BLOCKS, flush=True)
    matrix = np.stack(vectors, axis=1).astype(np.float64)
    grams = matrix @ matrix.transpose(0, 2, 1)
    (args.out / "deals.json").write_text(json.dumps(records) + "\n")
    np.savez(args.out / "grams.npz", **dict(zip(METHODS, grams)))
    report = summarize(grams, records)
    (args.out / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report)


if __name__ == "__main__":
    main()
