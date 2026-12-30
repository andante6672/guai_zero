"""Measure policy-gradient variation on repeated six-seat deals without updating weights."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch

from guai_zero.learning.actor_critic import opponent_baselines, sample_game
from guai_zero.game import GamePlay
from guai_zero.network import NetEvaluator, load_checkpoint
from guai_zero.train import make_batch

from benchmarks.training.actor_critic_pilot import GAMES, OPPONENTS, opponents
from benchmarks.arena.teacher_arena import ArenaEngine

BLOCKS = 16
REPEATS = 4
START = 38004
STRIDE = 66  # Multiple of six, to preserve the leader schedule.
METHODS = ("critic", "greedy", "opponent", "paired")


def references(rewards, greedy, labels):
    """Exclude the current rollout from every return-based baseline."""
    by_opponent = opponent_baselines(rewards, labels)
    return np.stack((np.broadcast_to(greedy[:, None], rewards.shape),
                     by_opponent, rewards[:, [1, 0, 3, 2]]), axis=-1)


def policy_gradients(model, samples, baselines):
    """Differentiate the policy loss only. Each column uses the same chosen actions."""
    return weighted_gradients(model, samples, baselines, len(samples), include_critic=True)


def weighted_gradients(model, samples, weights, divisor, *, include_critic=False):
    """Differentiate explicit advantages, or return baselines with the critic prepended."""
    params = [p for name, p in model.named_parameters() if not name.startswith("value_head.")]
    result = torch.zeros(weights.shape[1] + int(include_critic), sum(p.numel() for p in params))
    order = sorted(range(len(samples)), key=lambda i: len(samples[i].actions))
    end = len(order)
    while end:
        width = len(samples[order[end - 1]].actions)
        start = max(0, end - min(64, max(1, 16384 // width)))
        idx = order[start:end]
        states, moves, chosen, mask, returns = make_batch([samples[i] for i in idx])
        logits, values = model(states, moves, mask)
        nll = -logits.log_softmax(1).gather(1, chosen.argmax(1, keepdim=True)).squeeze(1)
        advantages = torch.as_tensor(weights[idx], dtype=values.dtype)
        if include_critic:
            refs = torch.cat((values.detach()[:, None], advantages), dim=1)
            advantages = returns[:, None] - refs
        losses = (advantages * nll[:, None]).sum(0) / divisor
        for i, loss in enumerate(losses):
            grad = torch.autograd.grad(loss, params, retain_graph=i + 1 < len(losses))
            result[i] += torch.nn.utils.parameters_to_vector(grad)
        end = start
    if not torch.isfinite(result).all():
        raise ValueError("Nonfinite policy gradient")
    return result.numpy()


def init_worker(args):
    global actor, others
    torch.set_num_threads(1)
    actor = NetEvaluator(load_checkpoint(args.parent))
    others = opponents(args)


def block(index):
    # Identical slot schedule, including leader, across blocks. Only shuffled hands differ.
    slots = np.random.default_rng(907).permutation(GAMES)
    labels = slots // 2 % len(OPPONENTS)
    trajectories = [[] for _ in range(REPEATS)]
    rewards = np.empty((GAMES, REPEATS))
    greedy = np.empty(GAMES)
    counts = np.zeros_like(rewards, dtype=int)
    for i, slot in enumerate(slots):
        seed = START + index * STRIDE + i
        team = int(slot % 2)
        opponent = others[OPPONENTS[labels[i]]]
        env = GamePlay()
        env.engine = ArenaEngine()

        def select(obs, actions):
            if len(actions) == 1:
                return actions[0]
            return (others["parent"] if obs.player % 2 == team else opponent)(obs, actions)

        scores = env.run_episode(select, seed, seed % 6)
        greedy[i] = (scores[team] - scores[1 - team]) / 8
        for rep in range(REPEATS):
            rows = sample_game(env, actor, opponent, seed=seed, team=team,
                               rng=np.random.default_rng([137, seed, rep]))
            trajectories[rep].extend(rows)
            counts[i, rep] = len(rows)
            rewards[i, rep] = env.cur_state.value(team)
    refs = references(rewards, greedy, labels)
    gradients = np.stack([policy_gradients(actor.model, rows,
                          np.repeat(refs[:, rep], counts[:, rep], axis=0))
                          for rep, rows in enumerate(trajectories)])
    records = dict(start=START + index * STRIDE, slots=slots.tolist(), returns=rewards.tolist(),
                   greedy=greedy.tolist(), decisions=counts.tolist())
    return records, gradients


def components(gram, repeat_count):
    """Nested design. Estimate noise due to resampling and the residual due to dealing."""
    gram = np.asarray(gram, dtype=np.float64)
    n = len(gram) // repeat_count
    group = np.repeat(np.arange(n), repeat_count)
    same = group[:, None] == group
    diagonal = np.diag(gram)
    norms = np.sqrt(diagonal)
    cos = gram / np.outer(norms, norms)
    same_pairs = same & ~np.eye(len(group), dtype=bool)
    within = diagonal.mean() - gram[same_pairs].mean()
    total = diagonal.mean() - gram[~same].mean()
    return dict(same_cos=float(cos[same_pairs].mean()), fresh_cos=float(cos[~same].mean()),
                same_negative=float((cos[same_pairs] < 0).mean()),
                fresh_negative=float((cos[~same] < 0).mean()),
                within=float(within), deal=float(total - within), total=float(total),
                mean_squared_norm=float(diagonal.mean()), cross_dot=float(gram[~same].mean()))


def uncertainty(grams, repeats):
    """Delete one independent block of deals at a time, keeping paired methods together."""
    groups = len(grams[0]) // repeats

    def estimates(matrices):
        stats = [components(g, repeats) for g in matrices]
        return np.array([[s["same_cos"], s["fresh_cos"], s["within"] / s["total"],
                          s["total"] / stats[0]["total"], s["fresh_cos"] - stats[0]["fresh_cos"]]
                         for s in stats])

    center = estimates(grams)
    omitted = []
    for group in range(groups):
        keep = np.repeat(np.arange(groups) != group, repeats)
        omitted.append(estimates(grams[:, keep][:, :, keep]))
    se = np.std(omitted, axis=0) * np.sqrt(groups - 1)
    names = ("same_cos", "fresh_cos", "within_fraction", "variance_ratio", "fresh_cos_gain")
    return {method: {name: [float(v), float(v - 1.96 * err), float(v + 1.96 * err)]
                     for name, v, err in zip(names, point, errors)}
            for method, point, errors in zip(METHODS, center, se)}


def summarize(grams, rows):
    counts = np.array([np.sum(row["decisions"], axis=0) for row in rows])
    blocks = len(rows)

    def report(start, stop):
        part = slice(start * REPEATS, stop * REPEATS)
        subset = grams[:, part, part].astype(np.float64)
        sizes = counts[start:stop].reshape(-1, 2)
        weights = sizes / sizes.sum(axis=1, keepdims=True)
        pair = np.zeros((len(weights), 2 * len(weights)))
        indices = np.arange(len(weights))
        pair[indices, 2 * indices] = weights[:, 0]
        pair[indices, 2 * indices + 1] = weights[:, 1]
        # Paired rollouts share each other's returns. Only compare independent pairs.
        single = {name: components(g, REPEATS) for name, g in zip(METHODS[:-1], subset)}
        paired = pair @ subset @ pair.T
        double = {name: components(g, REPEATS // 2) for name, g in zip(METHODS, paired)}
        stats = dict(single=single, double=double)
        if stop - start == blocks:
            stats["single_ci"] = uncertainty(subset[:-1], REPEATS)
            stats["double_ci"] = uncertainty(paired, REPEATS // 2)
        return stats

    return dict(first=report(0, blocks//2), second=report(blocks//2, blocks),
                combined=report(0, blocks))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("parent", "history", "out"):
        parser.add_argument("--"+key, type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rows, values = [], []
    with ProcessPoolExecutor(4, mp_context=get_context("spawn"), initializer=init_worker,
                             initargs=(args,)) as pool:
        for record, grads in pool.map(block, range(BLOCKS)):
            rows.append(record)
            values.append(grads)
            print(f"{len(rows)}/{BLOCKS} blocks", flush=True)
    (args.out/"deals.json").write_text(json.dumps(rows)+"\n")
    # Keep only dot products. They suffice for norms, variance, cosine and paired sums.
    matrix = np.stack(values).transpose(2, 0, 1, 3).reshape(len(METHODS), BLOCKS * REPEATS, -1)
    grams = matrix @ matrix.transpose(0, 2, 1)
    np.savez(args.out/"grams.npz", **dict(zip(METHODS, grams)))
    report = summarize(grams, rows)
    (args.out/"metrics.json").write_text(json.dumps(report, indent=2)+"\n")
    print(report["combined"])


if __name__ == "__main__":
    main()
