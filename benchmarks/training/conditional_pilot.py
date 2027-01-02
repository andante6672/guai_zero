"""B2.1 on-policy split-cost learning curves. The accepted parent stays frozen."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager, suppress
from hashlib import sha256
import json
from multiprocessing import get_context
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile
import time
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn.utils import parameters_to_vector

from guai_zero.game import GamePlay
from guai_zero.learning.actor_critic import opponent_baselines
from guai_zero.network import NetEvaluator, load_checkpoint
from benchmarks.arena.teacher_arena import ArenaEngine, rule_choice
from benchmarks.training.actor_critic_pilot import OPPONENTS, SEEDS, greedy
from benchmarks.training.singleton_pilot import SingletonPolicy

TRAIN_START = 120000
DEV_START = 186000
STAGES = (256, 1024, 4096, 16384, 65536)
SETTINGS = (("S", 16), ("N8", 16), ("N128", 16), ("N8", 64), ("N128", 64))
LR = 0.001
# Match the order of magnitude of the state block on the training-only probe.
INTERACTION_SCALE = 10.


def settings(stage, temperature):
    if temperature == .3:
        return (("N8", 16), ("N128", 16))
    if temperature != 1.:
        raise ValueError("Unknown temperature trial")
    return tuple((name, batch) for name, batch in SETTINGS if batch == 16 or stage <= 1024)


class ConditionalPolicy:
    def __init__(self, parent, variant, temperature=1.):
        if not np.isfinite(temperature) or temperature <= 0:
            raise ValueError("Expected a positive finite temperature")
        self.temperature = temperature
        self.parent = parent
        self.model = parent.base.model.requires_grad_(False)
        self.variant = variant
        if variant == "S":
            self.head = nn.Linear(1, 1, bias=False)
            nn.init.zeros_(self.head.weight)
        else:
            if variant not in ("N8", "N32", "N128", "A8", "A32", "A128", "I128"):
                raise ValueError("Unknown conditional policy")
            width = int(variant[1:])
            self.head = nn.Sequential(nn.Linear(2 * self.model.hidden + 1, width),
                                      nn.SiLU(), nn.Linear(width, 1))
            nn.init.zeros_(self.head[-1].weight)
            nn.init.zeros_(self.head[-1].bias)

    def unit_correction(self, state, action, splits):
        if self.variant == "S":
            return self.head.weight[0, 0]
        # Keep the action columns (and their initial weights) aligned across heads.
        if self.variant.startswith("A"):
            state = torch.zeros_like(state)
        elif self.variant == "I128":
            state = state * action * INTERACTION_SCALE
        features = torch.cat((state.expand_as(action), action, splits[:, None]), -1)
        return self.head(features).squeeze(-1)

    def scores(self, obs, moves):
        base, value, state, action, splits = self.parent.scores(obs, moves, return_embeddings=True)
        correction = self.unit_correction(state, action, splits)
        return base - splits * correction, value, base, splits

    @torch.inference_mode()
    def __call__(self, obs, moves):
        scores, value, _, _ = self.scores(obs, moves)
        return self.sampling_logits(scores).softmax(-1).numpy(), value.item()

    def sampling_logits(self, scores):
        return scores if self.temperature == 1. else scores / self.temperature


def setup(report_path, seed, variant, temperature=1.):
    report = json.loads(report_path.read_text(encoding="utf8"))
    path = Path(report["parent"].replace("\\", "/")) / f"actor-{seed}.pt"
    history = Path(report["history"].replace("\\", "/"))
    weights = report["weights"][str(seed)]
    if set(weights) != {"singleton", "rank_sum", "split_cost"}:
        raise ValueError("Need the full split-cost parent")
    parent = SingletonPolicy(load_checkpoint(path), weights)
    enemies = dict(parent=greedy(parent), rule=rule_choice,
                   history=greedy(NetEvaluator(load_checkpoint(history))))
    torch.manual_seed(seed)
    actor = ConditionalPolicy(parent, variant, temperature)
    source = dict(weights=weights, actor=sha256(path.read_bytes()).hexdigest(),
                  history=sha256(history.read_bytes()).hexdigest())
    return actor, enemies, source


def schedule(seed, offset, games):
    """Each 16-deal block is balanced by side, with 4 or 6 games per opponent."""
    for start in range(offset, offset + games, 16):
        slots = np.random.default_rng([seed, start, 16]).permutation(16)
        for i, slot in enumerate(slots):
            yield TRAIN_START + start + i, int(slot % 2), OPPONENTS[(slot // 2 + start // 16) % 3]


def rollout(actor, opponent, seed, deal, team):
    """Differentiate the sampled trajectory once, holding at most one game graph."""
    env = GamePlay()
    env.engine = ArenaEngine()
    rng = np.random.default_rng([seed, deal, team])
    logps = []
    metrics = np.zeros(6)

    def select(obs, moves):
        if len(moves) == 1:
            return moves[0]
        if obs.player % 2 != team:
            return opponent(obs, moves)
        scores, _, base, splits = actor.scores(obs, moves)
        scores = actor.sampling_logits(scores)
        logp = scores.log_softmax(-1)
        p = scores.detach().softmax(-1).numpy().astype(np.float64)
        p /= p.sum()
        chosen = rng.choice(len(p), p=p)
        logps.append(logp[chosen])
        best = p.argmax()
        entropy = -p.dot(logp.detach().numpy()) / np.log(len(p))
        d = splits.numpy()
        metrics[:] += (entropy, chosen != best, d.max() > 0, d.max() != d.min(),
                       best != base.argmax().item(), abs(logp[chosen].item() - np.log(p[chosen])))
        return moves[chosen]

    scores = env.run_episode(select, deal, deal % 6)
    reward = env.cur_state.value(team)
    if 8 * reward != scores[team] - scores[1-team]:
        raise ValueError("Unexpected terminal reward")
    params = tuple(actor.head.parameters())
    if logps:
        gradients = torch.autograd.grad(torch.stack(logps).sum(), params)
    else:
        gradients = tuple(torch.zeros_like(param) for param in params)
    return reward, gradients, len(logps), metrics


def update(actor, enemies, optimizer, seed, offset, games):
    start = perf_counter()
    records, gradients = [], []
    totals = np.zeros(6)
    for deal, team, name in schedule(seed, offset, games):
        reward, grad, count, metrics = rollout(actor, enemies[name], seed, deal, team)
        records.append(dict(deal=deal, team=team, opponent=name, reward=reward, decisions=count))
        totals += metrics
        gradients.append(grad)
    rewards = np.array([r["reward"] for r in records])
    advantage = rewards - opponent_baselines(rewards, [r["opponent"] for r in records])
    optimizer.zero_grad(set_to_none=True)
    params = tuple(actor.head.parameters())
    before = parameters_to_vector(params).detach()
    # A deal contributes the sum over its decisions, regardless of game length.
    for param, grads in zip(params, zip(*gradients)):
        direction = torch.from_numpy(-advantage / games).float() @ torch.stack(grads).flatten(1)
        param.grad = direction.view_as(param)
    norm = nn.utils.clip_grad_norm_(params, 5., error_if_nonfinite=True)
    optimizer.step()
    step = (parameters_to_vector(params).detach() - before).norm().item()
    decisions = sum(r["decisions"] for r in records)
    if not decisions or not np.isfinite(step) or not np.isfinite(totals).all():
        raise ValueError("Invalid on-policy update")
    fields = ("entropy", "non_top", "any_split", "varied_split", "changed", "logp_error")
    stats = dict(zip(fields, (totals / decisions).tolist()))
    return dict(games=offset+games, decisions=decisions, margin=float(rewards.mean()*8),
                grad_norm=norm.item(), step_norm=step, seconds=perf_counter()-start,
                **stats, records=records)


def peak_mb():
    if sys.platform == "win32":
        import ctypes
        # PROCESS_MEMORY_COUNTERS starts with two DWORDs and PeakWorkingSetSize.
        counters = (ctypes.c_size_t * 12)()
        if ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.c_void_p(-1), counters, ctypes.sizeof(counters)):
            return counters[8 // ctypes.sizeof(ctypes.c_size_t)] / 2**20
        return None
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (2**20 if sys.platform == "darwin" else 1024)


@contextmanager
def atomic_output(path):
    """Close the writer before replacing on Windows. Never truncate the last good save."""
    stream = NamedTemporaryFile(dir=path.parent, prefix=path.stem + ".", suffix=".tmp", delete=False)
    candidate = Path(stream.name)
    try:
        with stream:
            yield stream
    except BaseException:
        with suppress(OSError):
            candidate.unlink(missing_ok=True)
        raise
    for attempt in range(8):
        try:
            candidate.replace(path)
            return
        except PermissionError:
            if attempt == 7:
                print(f"Replace blocked. Target unchanged. Saved copy: {candidate}", flush=True)
                raise
            time.sleep(.25 * (attempt + 1))


def save(path, checkpoint):
    with atomic_output(path) as stream:
        torch.save(checkpoint, stream)


def fit(task):
    args, seed, variant, games = task
    torch.set_num_threads(1)
    temperature = getattr(args, "temperature", 1.)
    actor, enemies, source = setup(args.parent, seed, variant, temperature)
    optimizer = torch.optim.Adam(actor.head.parameters(), lr=LR)
    folder = args.out / f"{variant}-{games}-{seed}"
    folder.mkdir(exist_ok=True, parents=True)
    path = folder / "progress.pt"
    config = dict(source=source, seed=seed, variant=variant, games=games, lr=LR,
                  train_start=TRAIN_START, rng="per-deal-v1", temperature=temperature)
    if variant == "I128":
        config["interaction_scale"] = INTERACTION_SCALE
    log = []
    if path.exists():
        saved = torch.load(path, weights_only=True)
        log = saved["log"]
        if saved["config"] != config or saved["offset"] != games * len(log):
            raise ValueError("Checkpoint or schedule mismatch")
        actor.head.load_state_dict(saved["head"])
        optimizer.load_state_dict(saved["optimizer"])
        torch.set_rng_state(saved["rng"])
    for offset in range(len(log)*games, args.target, games):
        log.append(update(actor, enemies, optimizer, seed, offset, games))
        done = offset + games
        checkpoint = dict(config=config, offset=done, log=log, rng=torch.get_rng_state(),
                          head=actor.head.state_dict(), optimizer=optimizer.state_dict(), peak_mb=peak_mb())
        if done in STAGES:
            save(folder / f"{done}.pt", checkpoint)
        save(path, checkpoint)
        if done % 64 == 0:
            print(folder.name, done, round(sum(r["seconds"] for r in log), 2),
                  round(log[-1]["entropy"], 4), checkpoint["peak_mb"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", type=Path, required=True, help="Frozen split-cost metrics.json")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--target", type=int, choices=STAGES, default=256)
    parser.add_argument("--temperature", type=float, choices=(1., .3), default=1.,
                        help="0.3 runs the N8 and N128 temperature trial, updating every 16 games")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    tasks = [(args, seed, variant, games) for variant, games in settings(args.target, args.temperature)
             for seed in SEEDS]
    with ProcessPoolExecutor(args.workers, mp_context=get_context("spawn")) as pool:
        list(pool.map(fit, tasks))


if __name__ == "__main__":
    main()
