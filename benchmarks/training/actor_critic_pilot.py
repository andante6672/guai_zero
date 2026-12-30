"""Paired short-run actor-critic trial. Use only new deals for final evaluation."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch

from guai_zero.learning.actor_critic import opponent_baselines, sample_game, update
from guai_zero.game import GamePlay
from guai_zero.network import NetEvaluator, load_checkpoint, save_checkpoint
from benchmarks.arena.teacher_arena import ArenaEngine, rule_choice

SEEDS = (901, 907)
TRAIN_START = 36400
ROUNDS = 4
GAMES = 64
LEARNING_RATE = 0.00025
MODES = ("actor", "control")
OPPONENTS = ("parent", "history", "rule")


def greedy(net):
    def select(obs, actions):
        return actions[int(np.argmax(net(obs, actions)[0]))]
    return select


def opponents(args):
    return dict(rule=rule_choice, parent=greedy(NetEvaluator(load_checkpoint(args.parent))),
                history=greedy(NetEvaluator(load_checkpoint(args.history))))


def training_schedule(args, seed):
    """Keep hands, leader/action streams and team/opponent assignments separable."""
    train_start = getattr(args, "train_start", TRAIN_START)
    play_start = getattr(args, "play_start", None)
    schedule_seed = getattr(args, "schedule_seed", None)
    return (train_start, train_start if play_start is None else play_start,
            seed if schedule_seed is None else schedule_seed)


def fit(args, seed):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    others = opponents(args)
    models = {mode: load_checkpoint(args.parent) for mode in MODES}
    if args.split_policy_bias:
        for net in models.values():
            net.split_policy_bias()
    opts = {m: torch.optim.AdamW(net.parameters(), lr=LEARNING_RATE) for m, net in models.items()}
    progress = args.out / f"progress-{seed}.pt"
    log = []
    config = (seed, str(args.parent), str(args.history), GAMES, LEARNING_RATE)
    train_start, play_start, schedule_seed = training_schedule(args, seed)
    if train_start != TRAIN_START:
        config += ("train_start", train_start)
    if play_start != train_start:
        config += ("play_start", play_start)
    if schedule_seed != seed:
        config += ("schedule_seed", schedule_seed)
    if args.split_policy_bias:
        config += ("split_policy_bias",)
    if args.opponent_baseline:
        config += ("opponent_baseline",)
    if progress.exists():
        saved = torch.load(progress, weights_only=True)
        if saved["config"] != config:
            raise ValueError("Resume configuration mismatch")
        log = saved["log"]
        for m in MODES:
            models[m].load_state_dict(saved[m]["model"])
            opts[m].load_state_dict(saved[m]["optimizer"])
    for batch in range(len(log), ROUNDS):
        samples = []
        margins = []
        counts = []
        actor = NetEvaluator(models["actor"])
        schedule = np.random.default_rng([schedule_seed, batch]).permutation(GAMES)
        for i, slot in enumerate(schedule):
            deal = train_start + batch * GAMES + i
            play = play_start + batch * GAMES + i
            env = GamePlay()
            team = int(slot % 2)
            other = OPPONENTS[slot // 2 % len(OPPONENTS)]
            rows = sample_game(env, actor, others[other], seed=deal, team=team, leader=play % 6,
                               rng=np.random.default_rng([seed, play]))
            assert all(row.position.player % 2 == team and row.value == env.cur_state.value(team)
                       for row in rows)
            samples.extend(rows)
            counts.append(len(rows))
            margins.append(env.cur_state.value(team) * 8)
        baselines = None
        if args.opponent_baseline:
            labels = schedule // 2 % len(OPPONENTS)
            baselines = np.repeat(opponent_baselines(np.asarray(margins) / 8, labels), counts)
        metrics = {m: update(models[m], opts[m], samples, value_only=m == "control",
                             policy_baselines=baselines) for m in MODES}
        log.append(dict(batch=batch+1, decisions=len(samples), mean_margin=float(np.mean(margins)), **metrics))
        snapshot = {m: dict(model=models[m].state_dict(), optimizer=opts[m].state_dict()) for m in MODES}
        torch.save(dict(config=config, log=log, **snapshot), progress.with_suffix(".tmp"))
        progress.with_suffix(".tmp").replace(progress)
        print(seed, log[-1], flush=True)
    for m in MODES:
        save_checkpoint(args.out / f"{m}-{seed}.pt", models[m])
    return log


def init_arena(args):
    global players
    torch.set_num_threads(1)
    if getattr(args, "continue_from", None):
        players = dict(rule=rule_choice, history=greedy(NetEvaluator(load_checkpoint(args.history))))
        for seed in args.seeds:
            parent = load_checkpoint(args.continue_from / f"actor-{seed}.pt")
            players[f"parent-{seed}"] = greedy(NetEvaluator(parent))
    else:
        players = opponents(args)
    for m in MODES:
        for seed in getattr(args, "seeds", SEEDS):
            name = f"{m}-{seed}"
            players[name] = greedy(NetEvaluator(load_checkpoint(args.out / f"{name}.pt")))


def evaluate(deal, seeds=SEEDS):
    env = GamePlay()
    env.engine = ArenaEngine()

    def pair(model, opponent):
        margins = []
        for side in (0, 1):
            def play(obs, actions):
                if len(actions) == 1:
                    return actions[0]
                player = model if obs.player % 2 == side else opponent
                return players[player](obs, actions)
            scores = env.run_episode(play, deal, deal % 6)
            margins.append(scores[side] - scores[1 - side])
        return margins

    matches = {}
    for seed in seeds:
        parent = "parent" if "parent" in players else f"parent-{seed}"
        for opp in ("rule", "history"):
            if f"{parent}/{opp}" not in matches:
                matches[f"{parent}/{opp}"] = pair(parent, opp)
        for m in MODES:
            model = f"{m}-{seed}"
            for opp in (parent, "history", "rule"):
                matches[f"{model}/{opp}"] = pair(model, opp)
    return dict(seed=deal, matches=matches)


def summarize(rows, seeds=SEEDS):
    scores = {k: np.array([r["matches"][k] for r in rows]).mean(1) for k in rows[0]["matches"]}
    draws = np.random.default_rng(907).integers(len(rows), size=(10000, len(rows)))

    def metric(x):
        lo, hi = np.percentile(x[draws].mean(1), [2.5, 97.5])
        return [round(float(v), 4) for v in (x.mean(), lo, hi)]

    comparisons = []
    for seed in seeds:
        actor, control = f"actor-{seed}", f"control-{seed}"
        parent = "parent" if "parent/rule" in scores else f"parent-{seed}"
        gain = np.mean([scores[f"{actor}/{opp}"] - scores[f"{control}/{opp}"]
                        for opp in ("rule", "history")], axis=0)
        comparisons.append(dict(direct=scores[f"{actor}/{parent}"], control_gain=gain,
                                vs_rule=scores[f"{actor}/rule"],
                                rule_gain=scores[f"{actor}/rule"] - scores[f"{parent}/rule"]))
    combined = {k: metric(np.mean([row[k] for row in comparisons], axis=0)) for k in comparisons[0]}
    return dict(combined=combined, by_seed={seed: {k: metric(v) for k, v in row.items()}
                                           for seed, row in zip(seeds, comparisons)},
                all_matches={k: metric(v) for k, v in scores.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("parent", "history", "out"):
        parser.add_argument("--"+key, type=Path, required=True)
    parser.add_argument("--split-policy-bias", action="store_true",
                        help="Separate the learned action bias for leads and responses to each team")
    parser.add_argument("--opponent-baseline", action="store_true",
                        help="Use the other deals against the same opponent as the policy baseline")
    parser.add_argument("--seeds", nargs=2, type=int, default=SEEDS, help="Two independent training seeds")
    parser.add_argument("--train-start", type=int, default=TRAIN_START, help="First training deal")
    parser.add_argument("--play-start", type=int, help="Leader and action RNG offset (default: train-start)")
    parser.add_argument("--schedule-seed", type=int, help="Fix training teams and opponents across seeds")
    parser.add_argument("--eval-start", type=int, default=36800,
                        help="First of two 48-deal blocks separated by 200 seeds")
    args = parser.parse_args()
    starts = (args.eval_start, args.eval_start + 200)
    if len(set(args.seeds)) != 2 or min(*args.seeds, *training_schedule(args, args.seeds[0])) < 0:
        parser.error("Expected distinct training seeds and nonnegative seeds and offsets")
    if args.eval_start < 0 or any(start < args.train_start + ROUNDS * GAMES and start + 48 > args.train_start
                                for start in starts):
        parser.error("Evaluation seeds must be nonnegative and disjoint from training")
    args.out.mkdir(parents=True, exist_ok=True)
    ctx = get_context("spawn")
    with ProcessPoolExecutor(2, mp_context=ctx) as pool:
        logs = list(pool.map(fit, [args]*2, args.seeds))
    report = run_arena(args, starts)
    report.update(train_start=args.train_start, play_start=args.play_start, schedule_seed=args.schedule_seed,
                  eval_starts=starts, split_policy_bias=args.split_policy_bias,
                  opponent_baseline=args.opponent_baseline, training=dict(zip(args.seeds, logs)))
    (args.out / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report["combined"]["combined"])


def run_arena(args, starts):
    ctx = get_context("spawn")
    rows = []
    with ProcessPoolExecutor(4, mp_context=ctx, initializer=init_arena, initargs=(args,)) as pool:
        for start in starts:
            batch = []
            for row in pool.map(partial(evaluate, seeds=args.seeds), range(start, start+48)):
                batch.append(row)
                if len(batch) % 8 == 0:
                    print(start, len(batch), flush=True)
            rows.extend(batch)
            (args.out / f"pairs-{start}.json").write_text(json.dumps(batch) + "\n")
    return dict(first=summarize(rows[:48], args.seeds), second=summarize(rows[48:], args.seeds),
                combined=summarize(rows, args.seeds))


if __name__ == "__main__":
    main()
