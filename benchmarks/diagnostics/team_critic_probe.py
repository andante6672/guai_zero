"""Paired training-only critics for a frozen three-player shared policy."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from multiprocessing import get_context
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from guai_zero.learning.actor_critic import opponent_baselines, sample_game
from guai_zero.game import GamePlay
from guai_zero.network import NetEvaluator, load_checkpoint
from guai_zero.learning.team_critic import MODES, TeamCritic, team_features
from benchmarks.training.actor_critic_pilot import GAMES, OPPONENTS, opponents
from benchmarks.diagnostics.critic_probe import BLOCKS, STRIDE, EPOCHS, summarize
from benchmarks.diagnostics.gradient_probe import weighted_gradients
from benchmarks.arena.teacher_arena import ArenaEngine


def collect(actor, others, start, seed, batch):
    rows, states, records = [], [], []
    schedule = np.random.default_rng([seed, batch]).permutation(GAMES)
    labels = schedule // 2 % len(OPPONENTS)
    for i, slot in enumerate(schedule):
        deal = start + i
        team = int(slot % 2)
        name = OPPONENTS[labels[i]]
        env = GamePlay()
        env.engine = ArenaEngine()
        samples = sample_game(env, actor, others[name], seed=deal, team=team,
                              rng=np.random.default_rng([seed, deal]), critic_states=states)
        rows.extend(samples)
        records.append(dict(seed=deal, team=team, opponent=name, reward=env.cur_state.value(team),
                            decisions=len(samples)))
        env.engine.moves.cache_clear()
    rewards = np.array([r["reward"] for r in records])
    baselines = np.repeat(opponent_baselines(rewards, labels), [r["decisions"] for r in records])
    assert len(states) == len(rows) == len(baselines)
    assert all(s.curr_player == row.position.player and s.hands[s.curr_player] == row.position.hand
               for s, row in zip(states, rows))
    return rows, states, baselines, records


def init_worker(args, testing):
    global actor, others, models, config
    torch.set_num_threads(1)
    config = args
    actor = NetEvaluator(load_checkpoint(args.parent))
    others = opponents(args)
    if testing:
        models = [load_critic(args.out, mode) for mode in MODES]


def load_critic(folder, mode):
    saved = torch.load(folder / f"critic-{mode}.pt", weights_only=True)
    if saved["mode"] != mode:
        raise ValueError("Mismatched critic visibility")
    model = TeamCritic(mode)
    model.load_state_dict(saved["model"])
    return model.eval()


def data(index):
    rows, states, base, records = collect(actor, others, config.start + index * STRIDE, config.seed, index)
    y = np.array([r.value for r in rows]) - base
    x = torch.from_numpy(np.stack([team_features(s) for s in states]))
    return rows, x, y, records


def train_data(index):
    _, x, y, records = data(index)
    return x.numpy(), y.astype(np.float32), records


def evaluate(index):
    rows, x, y, records = data(index)
    with torch.inference_mode():
        errors = np.column_stack([y, *(y - m(x).numpy() for m in models)])
    grads = weighted_gradients(actor.model, rows, errors, GAMES)
    return grads, (errors ** 2).sum(0), records


def fit(mode, x, y, seed):
    torch.manual_seed(seed)
    model = TeamCritic(mode)
    opt = torch.optim.AdamW(model.parameters(), lr=0.001)
    log = []
    for _ in range(EPOCHS):
        for idx in torch.randperm(len(y)).split(512):
            loss = (model(x[idx]) - y[idx]).square().mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        with torch.no_grad():
            log.append((model(x) - y).square().mean().item())
    if not np.isfinite(log).all():
        raise ValueError("Nonfinite critic fit")
    return model.eval(), log


def compare(grams, squared, counts):
    names = ("opponent", *MODES)
    result = {}
    for a, b in [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]:
        result[f"{names[b]}_vs_{names[a]}"] = summarize(grams[[a, b]], squared[:, [a, b]], counts)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("parent", "history", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--start", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    if min(args.start, args.seed) < 0:
        parser.error("Expected nonnegative seed and start")
    torch.set_num_threads(1)
    args.out.mkdir(parents=True, exist_ok=True)

    def run(fn, start):
        results = []
        with ProcessPoolExecutor(4, mp_context=get_context("spawn"), initializer=init_worker,
                                 initargs=(args, start > 0)) as pool:
            for item in pool.map(fn, range(start, start + BLOCKS)):
                results.append(item)
                if len(results) % 8 == 0:
                    print(fn.__name__, len(results), flush=True)
        return zip(*results)

    t0 = perf_counter()
    x, y, train = run(train_data, 0)
    x = torch.from_numpy(np.concatenate(x))
    y = torch.from_numpy(np.concatenate(y))
    t1 = perf_counter()
    logs = {}
    for mode in MODES:
        model, logs[mode] = fit(mode, x, y, args.seed)
        torch.save(dict(mode=mode, model=model.state_dict()), args.out / f"critic-{mode}.pt")
    del x, y
    t2 = perf_counter()
    grads, squared, test = run(evaluate, BLOCKS)
    counts = np.array([sum(r["decisions"] for r in batch) for batch in test])
    matrix = np.stack(grads, axis=1).astype(np.float64)
    grams = matrix @ matrix.transpose(0, 2, 1)
    report = compare(grams, np.array(squared), counts)
    report.update(train_mse=logs, collect_seconds=t1-t0, fit_seconds=t2-t1, test_seconds=perf_counter()-t2,
                  seed=args.seed, start=args.start, parent=str(args.parent), history=str(args.history))
    np.savez(args.out / "stats.npz", grams=grams, squared=squared, counts=counts)
    (args.out / "deals.json").write_text(json.dumps(dict(train=train, test=test)) + "\n")
    (args.out / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report["full_vs_self"]["combined"])


if __name__ == "__main__":
    main()
