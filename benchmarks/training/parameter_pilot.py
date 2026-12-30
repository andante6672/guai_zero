"""Train a greedy policy by paired Gaussian parameter exploration on whole games."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from hashlib import sha256
import json
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch

from guai_zero.learning.actor_critic import update
from guai_zero.game import GamePlay
from guai_zero.network import NetEvaluator, load_checkpoint, save_checkpoint
from guai_zero.training_data import Sample

from benchmarks.training.actor_critic_pilot import GAMES, LEARNING_RATE, OPPONENTS, ROUNDS, SEEDS, greedy, opponents, run_arena
from benchmarks.arena.teacher_arena import ArenaEngine

PAIRS = GAMES // 2
SIGMA = 0.30
STEP = 0.12


def play(env, actor, opponent, team, seed):
    choices = []

    def select(obs, moves):
        if len(moves) == 1:
            return moves[0]
        if obs.player % 2 != team:
            return opponent(obs, moves)
        probs, _ = actor(obs, moves)
        idx = int(probs.argmax())
        selected = np.zeros_like(probs)
        selected[idx] = 1
        choices.append((replace(obs, history=()), tuple(moves), selected))
        return moves[idx]

    env.run_episode(select, seed, seed % 6)
    reward = env.cur_state.value(team)
    return reward, [Sample(*row, reward) for row in choices]


def loss_gradient(noise, scores):
    """Negative gradient of expected normalized margin under Gaussian perturbations."""
    delta = scores[:, 0] - scores[:, 1]
    return -(noise * delta[:, None, None]).mean(0) / (2 * SIGMA)


def promotion_checks(report):
    """Apply the existing B2 criteria to two held-out deal blocks and both seeds."""
    combined = report["combined"]
    checks = {}
    for key in ("direct", "control_gain"):
        checks[key + "_blocks"] = all(report[b]["combined"][key][0] > 0 for b in ("first", "second"))
        checks[key + "_seeds"] = (len(combined["by_seed"]) == 2 and
                                  all(row[key][0] > 0 for row in combined["by_seed"].values()))
        checks[key + "_interval"] = combined["combined"][key][1] > 0
    checks["rule_no_clear_drop"] = combined["combined"]["rule_gain"][2] >= 0
    return checks


def training_opponents(args, seed):
    """Only the rollout schedule changes. The arena always reads the original history."""
    players = opponents(args)
    if not getattr(args, "training_peers", None):
        return players, OPPONENTS, ()
    path = args.training_peers[args.seeds.index(seed)]
    peer = load_checkpoint(path)
    if peer.reveal:
        raise ValueError("Training peers must use player observations")
    players["peer"] = greedy(NetEvaluator(peer))
    schedule = tuple("peer" if name == "history" else name for name in OPPONENTS)
    return players, schedule, ("training_peer", str(path), sha256(path.read_bytes()).hexdigest())


def fit(args, seed):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    source = getattr(args, "continue_from", None)
    if source:
        args = argparse.Namespace(**{**vars(args), "parent": source / f"actor-{seed}.pt"})
    others, opponent_names, peer_config = training_opponents(args, seed)
    model = load_checkpoint(args.parent)
    if model.reveal:
        raise ValueError("Use a player-observation policy")
    model.enable_context_weights()
    weights = model.context_weights
    initial = weights.detach().clone()
    actor = NetEvaluator(model)
    policy_opt = torch.optim.Adam([weights], lr=STEP)
    value_opt = torch.optim.AdamW([p for p in model.parameters() if p is not weights], lr=LEARNING_RATE)
    path = args.out / f"progress-{seed}.pt"
    config = (str(args.parent), str(args.history), args.train_start, seed, PAIRS, SIGMA, STEP, LEARNING_RATE)
    distinct = getattr(args, "distinct_deals", False)
    if distinct:
        config += ("distinct_deals",)
    offset = 0
    if source:
        previous = torch.load(source / f"progress-{seed}.pt", weights_only=True)
        prior = previous["config"]
        offset = previous["log"][-1]["batch"]
        if (prior[1] != str(args.history) or prior[3:9] != config[3:9] or
                offset != args.batch_offset or
                any(not torch.equal(value, previous["model"][key]) for key, value in model.state_dict().items())):
            raise ValueError("Parent snapshot and training configuration disagree")
        policy_opt.load_state_dict(previous["policy_opt"])
        value_opt.load_state_dict(previous["value_opt"])
        config += ("batch_offset", offset)
    config += peer_config
    rank_only = getattr(args, "response_rank_only", False)
    if rank_only:
        config += ("response_rank_only",)
        active = torch.zeros_like(weights, dtype=torch.bool)
        active[2, 1] = True
        # Frozen coordinates must not drift from inherited Adam momentum.
        if weights in policy_opt.state:
            for key in ("exp_avg", "exp_avg_sq"):
                policy_opt.state[weights][key].masked_fill_(~active, 0)
    log = []
    if path.exists():
        saved = torch.load(path, weights_only=True)
        if saved["config"] != config:
            raise ValueError("Resume configuration mismatch")
        log = saved["log"]
        model.load_state_dict(saved["model"])
        policy_opt.load_state_dict(saved["policy_opt"])
        value_opt.load_state_dict(saved["value_opt"])
    for batch in range(len(log), getattr(args, "rounds", ROUNDS)):
        # Stateless streams let any complete batch be resumed independently.
        rng = np.random.default_rng([seed, offset + batch])
        schedule = rng.permutation(PAIRS)
        noise = torch.from_numpy(rng.standard_normal((PAIRS, 3, 3)).astype(np.float32))
        noise[:, 0, 2] = 0  # No pass on a lead.
        if rank_only:
            noise.masked_fill_(~active, 0)
        center = weights.detach().clone()
        samples, records = [], []
        scores = torch.empty(PAIRS, 2)
        for i, slot in enumerate(schedule):
            first = args.train_start + batch * PAIRS * (2 if distinct else 1) + i
            deals = (first, first + PAIRS if distinct else first)
            team = int(slot % 2)
            other = opponent_names[slot // 2 % len(opponent_names)]
            env = GamePlay()
            env.engine = ArenaEngine()
            for j, sign in enumerate((1, -1)):
                with torch.no_grad():
                    weights.copy_(center + sign * SIGMA * noise[i])
                reward, rows = play(env, actor, others[other], team, deals[j])
                scores[i, j] = reward
                samples.extend(rows)
            env.engine.moves.cache_clear()
            record = dict(deal=first, team=team, opponent=other, scores=scores[i].tolist())
            if distinct:
                record["minus_deal"] = deals[1]
            records.append(record)
        with torch.no_grad():
            weights.copy_(center)
        policy_opt.zero_grad(set_to_none=True)
        # The actor and control share exactly the same value-only update.
        stats = update(model, value_opt, samples, value_only=True)
        weights.grad = loss_gradient(noise, scores)
        if not torch.isfinite(weights.grad).all():
            raise ValueError("Nonfinite policy gradient")
        grad_norm = weights.grad.norm().item()
        policy_opt.step()
        log.append(dict(batch=offset+batch+1, decisions=len(samples), value=stats["value"],
                        grad_norm=grad_norm, weights=weights.tolist(), pairs=records))
        torch.save(dict(config=config, log=log, model=model.state_dict(),
                        policy_opt=policy_opt.state_dict(), value_opt=value_opt.state_dict()),
                   path.with_suffix(".tmp"))
        path.with_suffix(".tmp").replace(path)
        print(seed, offset+batch+1, len(samples), grad_norm, flush=True)
    save_checkpoint(args.out / f"actor-{seed}.pt", model)
    with torch.no_grad():
        weights.copy_(initial)
    save_checkpoint(args.out / f"control-{seed}.pt", model)
    return log


def configure_round(args, starts):
    args.rounds = ROUNDS
    args.batch_offset = 0
    used = set()
    if args.continue_from:
        if args.continue_from.resolve() == args.out.resolve():
            raise ValueError("Use a separate output directory to preserve the parent")
        report = json.loads((args.continue_from / "metrics.json").read_text())
        logs = report["training"]
        if not report["distinct_deals"] or set(logs) != set(map(str, args.seeds)):
            raise ValueError("Expected matching seeds and distinct training deals")
        args.distinct_deals = True
        previous = logs[str(args.seeds[0])]
        args.rounds = 2 * len(previous)
        args.batch_offset = previous[-1]["batch"]
        used.update(range(report["train_start"], report["train_start"] + GAMES * len(previous)))
        for start in report["eval_starts"]:
            used.update(range(start, start+48))
        used.update(report.get("prior_deals", []))
    args.prior_deals = sorted(used)
    train_count = args.rounds * (GAMES if args.distinct_deals else PAIRS)
    train = range(args.train_start, args.train_start + train_count)
    evaluation = {s+i for s in starts for i in range(48)}
    if not evaluation.isdisjoint(train) or not used.isdisjoint(train) or not used.isdisjoint(evaluation):
        raise ValueError("Training and evaluation must use fresh, disjoint deals")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    origin = parser.add_mutually_exclusive_group(required=True)
    origin.add_argument("--parent", type=Path)
    origin.add_argument("--continue-from", type=Path,
                        help="Restore each seed's previous round and double its fresh training budget")
    for key in ("history", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--seeds", nargs=2, type=int, default=SEEDS)
    parser.add_argument("--training-peers", nargs=2, type=Path, metavar=("FIRST", "SECOND"),
                        help="Replace the history opponent only in training, one frozen checkpoint per seed")
    parser.add_argument("--train-start", type=int, required=True)
    parser.add_argument("--eval-start", type=int, required=True)
    parser.add_argument("--distinct-deals", action="store_true",
                        help="Deal a different hand for each sign, using 64 fresh deals per batch")
    parser.add_argument("--response-rank-only", action="store_true",
                        help="Explore only the rank weight when responding to an opponent")
    args = parser.parse_args()
    starts = (args.eval_start, args.eval_start + 200)
    if len(set(args.seeds)) != 2 or min(*args.seeds, args.train_start, args.eval_start) < 0:
        parser.error("Expected distinct training seeds and nonnegative offsets")
    try:
        configure_round(args, starts)
    except ValueError as exc:
        parser.error(str(exc))
    args.out.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(2, mp_context=get_context("spawn")) as pool:
        logs = list(pool.map(fit, [args]*2, args.seeds))
    report = run_arena(args, starts)
    report["checks"] = promotion_checks(report)
    if args.response_rank_only:
        report["response_rank_only"] = True
    if args.training_peers:
        report["training_peers"] = dict(zip(args.seeds, map(str, args.training_peers)))
    if args.continue_from:
        report.update(continued_from=str(args.continue_from), batch_offset=args.batch_offset,
                      prior_deals=args.prior_deals)
    report.update(train_start=args.train_start, eval_starts=starts, sigma=SIGMA, step=STEP,
                  distinct_deals=args.distinct_deals,
                  training=dict(zip(args.seeds, logs)))
    (args.out / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report["combined"]["combined"])


if __name__ == "__main__":
    main()
