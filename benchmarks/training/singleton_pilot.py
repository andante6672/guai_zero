"""Learn singleton, pass or physical rank adjustments for a hidden policy."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch

from guai_zero.encoder.features import action_features, observation_features
from guai_zero.game import GamePlay
from guai_zero.game.card_basics import RANK_ORDER_DEFAULT, Rank
from guai_zero.game.hand_code import RANK_TOTAL, patch_entries
from guai_zero.network import NetEvaluator, load_checkpoint
from guai_zero.strategy.heuristic import choose
from benchmarks.training import actor_critic_pilot as arena
from benchmarks.diagnostics.first_choice import context
from benchmarks.training.parameter_pilot import PAIRS, SIGMA, STEP, loss_gradient, play, promotion_checks


def rank_sum(move):
    """Sum signed distances from rank two over the physical cards spent."""
    two = RANK_ORDER_DEFAULT[Rank.TWO]
    return sum((two - rank) * RANK_TOTAL[packed] for rank, packed in patch_entries(move.cards)) / 10


def split_count(hand, move):
    """Count physical ranks used only in part, including either joker rank."""
    return sum(RANK_TOTAL[hand[r]] > RANK_TOTAL[packed] for r, packed in patch_entries(move.cards))


def singleton_delta(hand, move):
    """Change in number of non-joker ranks containing exactly one physical card."""
    delta = 0
    for rank, packed in patch_entries(move.cards):
        if rank < len(hand) - 2:
            n = RANK_TOTAL[hand[rank]]
            delta += int(n - RANK_TOTAL[packed] == 1) - int(n == 1)
    return delta


def singleton_logits(logits, change, moves, weight):
    """Keep each group's best strength score and rank its realizations independently."""
    if isinstance(weight, dict):
        passed = logits.new_tensor([m.is_pass for m in moves])
        return logits + weight["singleton"] * change + weight["pass"] * passed
    if not isinstance(weight, (tuple, list)):
        return logits + weight * change
    strength, cards = weight
    outer = logits + strength * change
    if strength == cards:
        return outer
    # Group by exact comparison key. Pass forms a singleton group.
    groups = {}
    index = [groups.setdefault((m.combo_type, m.key_rank_level), len(groups)) for m in moves]
    index = torch.tensor(index, device=logits.device)

    def maxima(scores):
        best = scores.new_full((len(groups),), -torch.inf)
        best.scatter_reduce_(0, index, scores, reduce="amax")
        return best[index]

    inner = logits + cards * change
    return maxima(outer) + (inner - maxima(inner))


class SingletonPolicy:
    def __init__(self, model, weight=0.0, *, residual=None):
        if model.reveal:
            raise ValueError("Expected a hidden policy")
        self.base = NetEvaluator(model)
        self.rank_sum = 0.0
        self.split_cost = 0.0
        if isinstance(weight, dict) and "rank_sum" in weight:
            self.split_cost = weight.get("split_cost", 0.)
            self.rank_sum, weight = weight["rank_sum"], weight["singleton"]
        if isinstance(weight, dict) and "residual" in weight:
            residual, weight = weight["residual"], weight["singleton"]
        self.weight = weight
        self.residual = None
        if residual is not None:
            self.residual = torch.as_tensor(residual, dtype=model.policy_bias.weight.dtype)
            if self.residual.shape != (model.hidden,) or not torch.isfinite(self.residual).all():
                raise ValueError("Expected one finite residual coefficient per hidden feature")

    @torch.inference_mode()
    def __call__(self, obs, moves):
        scores, value = self.scores(obs, moves)
        return scores.softmax(-1).numpy(), float(value.item())

    @torch.no_grad()
    def scores(self, obs, moves, *, return_embeddings=False, return_inputs=False):
        if obs.player != obs.curr_player:
            raise ValueError("Expected the acting player's observation")
        states = torch.from_numpy(observation_features(obs)[None])
        actions = torch.from_numpy(action_features(moves)[None])
        logits, value, *features = self.base.model(states, actions, residual=self.residual,
                                                  return_embeddings=return_embeddings)
        scores, splits = self.adjust_scores(obs, moves, logits[0], return_embeddings)
        if return_embeddings:
            state, action = features
            return scores, value, state[0], action[0], splits
        if return_inputs:
            return scores, value, states[0], actions[0]
        return scores, value

    def adjust_scores(self, obs, moves, scores, need_splits=False):
        adjust = self.weight and not obs.finish_order and context(obs) == "opponent"
        rank_adjust = (self.rank_sum or self.split_cost) and context(obs) != "teammate"
        splits = None
        if adjust:
            change = scores.new_tensor([singleton_delta(obs.hand, m) for m in moves])
            scores = singleton_logits(scores, change, moves, self.weight)
        if need_splits or (rank_adjust and self.split_cost):
            splits = scores.new_tensor([split_count(obs.hand, m) for m in moves])
        if rank_adjust:
            scores = scores + self.rank_sum * scores.new_tensor([rank_sum(m) for m in moves])
            if self.split_cost:
                scores = scores - self.split_cost * splits
        return scores, splits


def restore_updates(weight, optimizer, updates, pass_weight=None):
    """Rebuild the small Adam state from recorded gradients, checking each checkpoint."""
    for update in updates:
        gradient, expected = update["gradient"], update["weight"]
        if update.get("reset_adam"):
            optimizer.state.clear()
        optimizer.zero_grad(set_to_none=True)
        if isinstance(gradient, dict):
            if pass_weight is None:
                raise ValueError("Missing pass parameter for recorded updates")
            pass_weight.grad = pass_weight.new_tensor([gradient["pass"]])
            gradient = gradient["singleton"]
        weight.grad = weight.new_tensor(gradient).reshape_as(weight)
        optimizer.step()
        if isinstance(expected, dict):
            if pass_weight is None or pass_weight.item() != expected["pass"]:
                raise ValueError("Recorded pass update does not match its gradient")
            expected = expected["singleton"]
        if not torch.equal(weight.detach(), weight.new_tensor(expected).reshape_as(weight)):
            raise ValueError("Recorded singleton update does not match its gradient")


def configure_round(args, starts):
    learn_rank = getattr(args, "rank_sum", False)
    learn_cost = getattr(args, "split_cost", False)
    if learn_cost and not learn_rank:
        raise ValueError("Split cost requires --rank-sum")
    args.frozen_batches = 0
    if learn_rank and not args.continue_from:
        raise ValueError("Rank sum needs a frozen singleton parent")
    args.rounds = arena.ROUNDS
    args.updates = {s: [] for s in args.seeds}
    args.initial = {s: 0.0 for s in args.seeds}
    used = set()
    if args.continue_from:
        if args.out.resolve() == args.continue_from.resolve():
            raise ValueError("Use a separate output directory")
        previous = json.loads((args.continue_from / "metrics.json").read_text())
        if (learn_cost and not previous.get("rank_sum")) or (previous.get("split_cost") and not learn_cost):
            raise ValueError("Split cost requires a rank-sum parent and must be retained on continuation")
        if (previous.get("residual") or (previous.get("rank_sum") and not learn_rank)
                or set(previous["weights"]) != set(map(str, args.seeds))
                or bool(previous.get("weight_order")) != args.split_singletons
                or (previous.get("learn_pass") and not args.learn_pass)
                or Path(previous["history"]).resolve() != args.history.resolve()
                or (previous["sigma"], previous["step"]) != (SIGMA, STEP)):
            raise ValueError("Singleton parent configuration mismatch")
        args.parent = Path(previous["parent"])
        length = len(previous["training"][str(args.seeds[0])])
        args.frozen_batches = previous.get("frozen_batches", 0)
        args.rounds = 2 * length
        used.update(previous.get("prior_deals", []))
        used.update(range(previous["train_start"], previous["train_start"] + length * arena.GAMES))
        for start in previous["eval_starts"]:
            used.update(range(start, start+48))
        root = args.continue_from.parent
        holdout = root / "holdout/metrics.json"
        if previous.get("rank_sum") and holdout.exists():
            for start in json.loads(holdout.read_text())["starts"]:
                used.update(range(start, start+48))
        recheck = root / "recheck/starts.json"
        if previous.get("rank_sum") and recheck.exists():
            for start in json.loads(recheck.read_text()):
                used.update(range(start, start+48))
        for s in args.seeds:
            logs = previous["training"][str(s)]
            earlier = previous.get("prior_updates", {}).get(str(s), [])
            saved = previous["weights"][str(s)]
            key = "split_cost" if previous.get("split_cost") else "rank_sum"
            expected = saved[key] if previous.get("rank_sum") else saved
            offset = previous.get("frozen_batches", 0) + len(earlier)
            if (not length or len(logs) != length or logs[-1]["weight"] != expected
                    or [b["batch"] for b in logs] != list(range(offset+1, offset+length+1))):
                raise ValueError("Incomplete singleton parent training log")
            args.initial[s] = saved
            if learn_cost and not previous.get("split_cost"):
                # Preserve global batch numbers but start Adam at zero for the new scalar.
                args.frozen_batches = offset + length
                args.initial[s] = dict(saved, split_cost=0.)
                continue
            if learn_rank and not previous.get("rank_sum"):
                if length != 4 or earlier or not isinstance(saved, (int, float)):
                    raise ValueError("Rank sum starts at the fourth singleton batch")
                # Begin a new optimizer and RNG schedule for the new coefficient.
                args.rounds = arena.ROUNDS
                args.initial[s] = dict(singleton=saved, rank_sum=0.)
                continue
            args.updates[s] = earlier + [{k: b[k] for k in ("weight", "gradient", "reset_adam") if k in b}
                                        for b in logs]
    args.prior_deals = sorted(used)
    train = set(range(args.train_start, args.train_start + args.rounds * arena.GAMES))
    evaluation = {d for s in starts for d in range(s, s+48)}
    if train & evaluation or used & (train | evaluation):
        raise ValueError("Training and evaluation must use fresh disjoint deals")


def training_opponent(slot, h1_pool):
    # Each slot is a +/- pair on one side. The first 24 slots give 8 pairs
    # per original opponent, balanced across sides, before shuffling.
    if h1_pool and slot >= 3 * PAIRS // 4:
        return "h1"
    return arena.OPPONENTS[slot // 2 % len(arena.OPPONENTS)]


def fit(args, seed):
    torch.set_num_threads(1)
    path = args.parent / f"actor-{seed}.pt"
    actor = SingletonPolicy(load_checkpoint(path))
    others = arena.opponents(argparse.Namespace(parent=path, history=args.history))
    h1_pool = getattr(args, "h1_pool", False)
    if h1_pool:
        others["h1"] = choose
    split = getattr(args, "split_singletons", False)
    learn_pass = getattr(args, "learn_pass", False)
    weight = torch.nn.Parameter(torch.zeros(2 if split else 1))
    # Separate Adam counters let a new pass bias start at step zero on continuation.
    pass_weight = torch.nn.Parameter(torch.zeros(1)) if learn_pass else None
    params = [weight, pass_weight] if learn_pass else [weight]
    optimizer = torch.optim.Adam(params, lr=STEP)
    restore_updates(weight, optimizer, args.updates[seed], pass_weight)
    learn_rank = getattr(args, "rank_sum", False)
    coefficient = "split_cost" if getattr(args, "split_cost", False) else "rank_sum"
    if learn_rank:
        actor = SingletonPolicy(actor.base.model, args.initial[seed])
        if weight.item() != args.initial[seed][coefficient]:
            raise ValueError("Restored coefficient does not match parent")
    residual = getattr(args, "residual", False)
    if residual:
        if split or learn_pass or weight.item() != args.initial[seed]:
            raise ValueError("Expected the restored scalar singleton parent")
        actor.weight = weight.item()
        model = actor.base.model.requires_grad_(False)
        weight = torch.nn.Parameter(torch.zeros(model.hidden))
        params = [weight]
        optimizer = torch.optim.Adam(params, lr=STEP)

    def pack(values):
        if learn_pass:
            return {"singleton": values[0], "pass": values[1]}
        return values if split or residual else values[0]

    offset = getattr(args, "frozen_batches", 0) + len(args.updates[seed])
    others["parent"] = arena.greedy(SingletonPolicy(actor.base.model, args.initial[seed]))
    progress = args.out / f"progress-{seed}.json"
    config = dict(seed=seed, parent=str(path), history=str(args.history), train_start=args.train_start,
                  split=split, prior=args.updates[seed], sigma=SIGMA, step=STEP, games=arena.GAMES)
    if learn_rank:
        config["rank_sum"] = args.initial[seed]
        if coefficient == "split_cost":
            config["frozen_batches"] = args.frozen_batches
    if learn_pass:
        config["learn_pass"] = True
    if h1_pool:
        config["h1_pool"] = True
    if residual:
        config["residual"] = True
    same_deal = getattr(args, "same_deal", False)
    if same_deal:
        config["same_deal"] = True
    if getattr(args, "reset_adam", False):
        config["reset_adam"] = True
    log = []
    if progress.exists():
        saved = json.loads(progress.read_text())
        if saved["config"] != config:
            raise ValueError("Singleton resume configuration mismatch")
        log = saved["log"]
        restore_updates(weight, optimizer, log, pass_weight)
    for batch in range(len(log), args.rounds):
        reset = batch == 0 and config.get("reset_adam", False)
        if reset:
            # Keep the restored policy and global RNG offset. Restart only Adam.
            optimizer.state.clear()
        rng = np.random.default_rng([seed, offset + batch])
        slots = rng.permutation(PAIRS)
        # Keep the first perturbation stream identical to the single-weight control.
        center = torch.cat(params).tolist()
        draws = rng.standard_normal((len(center), PAIRS)).astype(np.float32)
        noise = torch.from_numpy(draws.T.copy()).unsqueeze(-1)
        scores = torch.empty(PAIRS, 2)
        games = []
        for i, slot in enumerate(slots):
            side = int(slot % 2)
            other = training_opponent(slot, h1_pool)
            for j, sign in enumerate((1, -1)):
                if residual:
                    actor.residual = weight.detach() + sign * SIGMA * noise[i, :, 0]
                elif learn_rank:
                    setattr(actor, coefficient, center[0] + sign * SIGMA * draws[0, i].item())
                else:
                    actor.weight = pack([w + sign * SIGMA * z for w, z in zip(center, draws[:, i].tolist())])
                # Reserve the same block in both arms. Only the negative deal changes.
                deal = args.train_start + batch * arena.GAMES + i + (0 if same_deal else j * PAIRS)
                env = GamePlay()
                env.engine = arena.ArenaEngine()
                reward, choices = play(env, actor, others[other], side, deal)
                env.engine.moves.cache_clear()
                scores[i, j] = reward
                games.append(dict(deal=deal, team=side, opponent=other, reward=reward,
                                  weight=getattr(actor, coefficient) if learn_rank else actor.weight,
                                  decisions=len(choices)))
        gradient = loss_gradient(noise, scores).flatten()
        weight.grad = gradient[:weight.numel()]
        if learn_pass:
            pass_weight.grad = gradient[1:]
        optimizer.step()
        updated = torch.cat(params)
        if not torch.isfinite(updated).all():
            raise ValueError("Nonfinite policy update")
        log.append(dict(batch=offset+batch+1, games=games, weight=pack(updated.tolist()),
                        gradient=pack(gradient.tolist())))
        if reset:
            log[-1]["reset_adam"] = True
        progress.with_suffix(".tmp").write_text(json.dumps(dict(config=config, log=log)) + "\n")
        progress.with_suffix(".tmp").replace(progress)
        status = f"residual norm={updated.norm().item():.4f}" if residual else log[-1]["weight"]
        print(seed, offset+batch+1, status, flush=True)
    return log


def init_arena(args, weights):
    torch.set_num_threads(1)
    arena.players = dict(rule=arena.rule_choice, history=arena.greedy(NetEvaluator(load_checkpoint(args.history))))
    for seed in args.seeds:
        model = load_checkpoint(args.parent / f"actor-{seed}.pt")
        parent = arena.greedy(SingletonPolicy(model, args.initial[seed]))
        arena.players[f"parent-{seed}"] = parent
        arena.players[f"control-{seed}"] = parent
        arena.players[f"actor-{seed}"] = arena.greedy(SingletonPolicy(model, weights[seed]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--parent", type=Path)
    source.add_argument("--continue-from", type=Path, help="Resume a singleton round and double its budget")
    for key in ("history", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--seeds", nargs=2, type=int, required=True)
    parser.add_argument("--train-start", type=int, required=True)
    parser.add_argument("--eval-start", type=int, required=True)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--split-singletons", action="store_true",
                       help="Learn separate weights for group strength and within-group cards")
    modes.add_argument("--learn-pass", action="store_true",
                       help="Learn a pass bias alongside the shared singleton weight")
    modes.add_argument("--rank-sum", action="store_true",
                       help="Freeze the singleton coefficient and learn the physical rank sum weight")
    parser.add_argument("--split-cost", action="store_true",
                        help="With --rank-sum, freeze both coefficients and learn a per-rank split cost")
    args = parser.parse_args()
    starts = (args.eval_start, args.eval_start + 200)
    if len(set(args.seeds)) != 2 or min(*args.seeds, args.train_start, args.eval_start) < 0:
        parser.error("Expected distinct seeds and nonnegative offsets")
    try:
        configure_round(args, starts)
    except ValueError as exc:
        parser.error(str(exc))
    args.out.mkdir(parents=True, exist_ok=True)
    ctx = get_context("spawn")
    with ProcessPoolExecutor(2, mp_context=ctx) as pool:
        training = dict(zip(args.seeds, pool.map(partial(fit, args), args.seeds)))
    weights = {s: log[-1]["weight"] for s, log in training.items()}
    if args.rank_sum:
        coefficient = "split_cost" if args.split_cost else "rank_sum"
        weights = {s: {**args.initial[s], coefficient: w} for s, w in weights.items()}
    rows = []
    with ProcessPoolExecutor(4, mp_context=ctx, initializer=init_arena, initargs=(args, weights)) as pool:
        for start in starts:
            block = list(pool.map(partial(arena.evaluate, seeds=args.seeds), range(start, start+48)))
            (args.out / f"pairs-{start}.json").write_text(json.dumps(block) + "\n")
            rows.extend(block)
    report = dict(first=arena.summarize(rows[:48], args.seeds), second=arena.summarize(rows[48:], args.seeds),
                  combined=arena.summarize(rows, args.seeds), training=training, weights=weights,
                  parent=str(args.parent), history=str(args.history), train_start=args.train_start,
                  eval_starts=starts, sigma=SIGMA, step=STEP)
    report["checks"] = promotion_checks(report)
    if args.rank_sum:
        report["rank_sum"] = True
    if args.split_cost:
        report.update(split_cost=True, frozen_batches=args.frozen_batches)
    if args.split_singletons:
        report["weight_order"] = ["strength", "cards"]
    if args.learn_pass:
        report["learn_pass"] = True
    if args.continue_from:
        report.update(continued_from=str(args.continue_from), prior_deals=args.prior_deals,
                      prior_updates=args.updates, initial=args.initial)
    (args.out / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report["combined"]["combined"])


if __name__ == "__main__":
    main()
