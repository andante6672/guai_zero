"""B2.4: parallel on-policy games, packed CPU/CUDA updates, two paired training seeds."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
import ctypes
import json
import math
from multiprocessing import get_context
import os
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
import torch
from torch import nn

from guai_zero.encoder.features import STATE_DIM, ACTION_DIM, observation_features, action_features
from guai_zero.learning.actor_critic import opponent_baselines
from guai_zero.mcts.cpu_affinity import available_cpus, detect_cpu_pools, pin_process
from benchmarks.training import conditional_eval as dev
from benchmarks.training.action_control import PARENT, ROOT, write_json
from benchmarks.training.conditional_pilot import (
    ArenaEngine, GamePlay, SEEDS, TRAIN_START, atomic_output, save, schedule, setup,
)

TEMPERATURE = .1
LR = 3e-5
FINAL_START = 186912
EXTRA_START = 1_000_000
STAGES = (4096, 16384, 65536, 131072, 262144, 524288)


class Residual(nn.Module):
    """Learn a bounded logit correction for every legal action, including pass."""
    def __init__(self, width):
        super().__init__()
        self.state = nn.Sequential(nn.Linear(STATE_DIM, width), nn.LayerNorm(width), nn.SiLU(),
                                   nn.Linear(width, width), nn.SiLU(), nn.Linear(width, width),
                                   nn.SiLU(), nn.Linear(width, 128))
        self.action = nn.Sequential(nn.Linear(ACTION_DIM, 256), nn.SiLU(),
                                    nn.Linear(256, 128), nn.LayerNorm(128))
        nn.init.zeros_(self.state[-1].weight)
        nn.init.zeros_(self.state[-1].bias)

    def forward(self, state, actions, owner=None):
        query = self.state(state)
        if owner is not None:
            query = query.index_select(0, owner)
        score = (query * self.action(actions)).sum(-1) / math.sqrt(128)
        return .5 * score.tanh()


class Player:
    def __init__(self, parent, net):
        self.parent, self.net = parent, net

    def scores(self, obs, moves):
        base, value = self.parent.scores(obs, moves)
        x = torch.from_numpy(observation_features(obs))
        a = torch.from_numpy(action_features(moves))
        return base + self.net(x, a), value, x, a, base

    def __call__(self, obs, moves):
        z, value, *_ = self.scores(obs, moves)
        return (z / TEMPERATURE).softmax(0).numpy(), value.item()


def deals(seed, offset, count):
    # Match the first 16k games exactly. Never train through any development range.
    for deal, team, opponent in schedule(seed, offset, count):
        index = deal - TRAIN_START
        if index >= 16384:
            deal = EXTRA_START + index - 16384
        yield seed, deal, team, opponent


def topology(requested, mode):
    try:
        cpus = available_cpus()
        p, e = detect_cpu_pools(cpus)
    except (OSError, ValueError, AttributeError):
        p, e = frozenset(), frozenset()
    logical = len(p | e) or (os.cpu_count() or 1)
    if mode == "p" and not (p and e):
        raise ValueError("P/E classes unavailable. Use --affinity auto or os.")
    hybrid = bool(p and e and mode != "os")
    default = max(1, len(p)//2 + (len(e) if mode != "p" else 0)) if hybrid else max(1, logical//2)
    count = requested or min(16, default)
    masks = [()] * count
    if hybrid:
        fast = count if mode == "p" else max(1, round(count * max(1, len(p)//2) / default))
        masks = [tuple(sorted(p))] * fast + [tuple(sorted(e))] * (count-fast)
    return masks, dict(logical=logical, p=sorted(p), e=sorted(e), workers=count,
                       affinity=mode if hybrid else "os", worker_masks=masks)


def initialize(shared, assignments):
    global players
    mask = assignments.get()
    if mask:
        pin_process(frozenset(mask))
    torch.set_num_threads(1)
    players = {}
    for seed in SEEDS:
        p, enemies, _ = setup(PARENT, seed, "S", TEMPERATURE)
        players[seed] = (Player(p.parent, shared), p, enemies)


def sample(z, base, rng):
    logp = (z / TEMPERATURE).log_softmax(0)
    probs = logp.exp().numpy().astype(np.float64)
    probs /= probs.sum()
    chosen = rng.choice(len(z), p=probs)
    return (len(z), chosen, logp[chosen].item(), chosen != probs.argmax(),
            z.argmax().item() != base.argmax().item(), -probs.dot(logp.numpy()) / np.log(len(z)))


def finish(env, team, states, actions, bases, steps):
    reward = env.cur_state.value(team)
    scores = env.cur_state.scores
    if reward * 8 != scores[team] - scores[1-team]:
        raise ValueError("Terminal reward mismatch")
    trace = (np.stack(states), np.concatenate(actions), np.concatenate(bases), np.array(steps)) if steps else None
    return reward, trace


@torch.inference_mode()
def play(job, engine=ArenaEngine):
    seed, deal, team, opponent = job
    actor, _, enemies = players[seed]
    rng = np.random.default_rng([seed, deal, team])
    states, actions, bases, steps = [], [], [], []
    env = GamePlay()
    env.engine = engine()

    def select(obs, moves):
        if len(moves) == 1:
            return moves[0]
        if obs.player % 2 != team:
            return enemies[opponent](obs, moves)
        z, _, x, a, base = actor.scores(obs, moves)
        states.append(x.numpy())
        actions.append(a.numpy())
        bases.append(base.numpy())
        steps.append(sample(z, base, rng))
        return moves[steps[-1][1]]

    env.run_episode(select, deal, deal % 6)
    env.engine.moves.cache_clear()
    return finish(env, team, states, actions, bases, steps)


def chosen_logp(logits, owner, picked):
    """Per-decision log softmax on a flat list of variable-length candidate sets."""
    maxima = logits.new_full(picked.shape, -torch.inf)
    maxima.scatter_reduce_(0, owner, logits.detach(), reduce="amax")
    centered = logits - maxima[owner]
    sums = torch.zeros_like(maxima).scatter_add_(0, owner, centered.exp())
    return centered[picked] - sums.log()


def update(net, optimizer, jobs, games, device):
    rewards = np.array([g[0] for g in games])
    advantages = rewards - opponent_baselines(rewards, [job[-1] for job in jobs])
    optimizer.zero_grad(set_to_none=True)
    errors, stats = [], []
    # Limit activation memory, retaining the full-batch per-game gradient weighting.
    for start in range(0, len(games), 8):
        subset = [(a, t) for a, (_, t) in zip(advantages[start:start+8], games[start:start+8]) if t]
        if not subset:
            continue
        x, actions, base, steps = [np.concatenate(v) for v in zip(*(t for _, t in subset))]
        lengths = steps[:, 0].astype(np.int64)
        owner = np.repeat(np.arange(len(steps), dtype=np.int64), lengths)
        picked = np.cumsum(lengths) - lengths + steps[:, 1].astype(np.int64)
        adv = np.repeat([a for a, _ in subset], [len(t[-1]) for _, t in subset]).astype(np.float32)
        x, actions, base, owner, picked, adv = [torch.from_numpy(v).to(device)
                                               for v in (x, actions, base, owner, picked, adv)]
        z = base + net(x, actions, owner)
        logp = chosen_logp(z / TEMPERATURE, owner, picked)
        errors.append((logp.detach() - torch.as_tensor(steps[:, 2], device=device)).abs().max())
        (-(adv * logp).sum() / len(jobs)).backward()
        stats.append(steps)
    if not stats:
        raise ValueError("No trainable decisions")
    error = torch.stack(errors).max().item()
    if not error < .002:
        raise ValueError(f"CPU rollout vs learner log probability mismatch: {error}")
    norm = nn.utils.clip_grad_norm_(net.parameters(), 5., error_if_nonfinite=True)
    optimizer.step()
    steps = np.concatenate(stats)
    return dict(decisions=len(steps), margin=rewards.mean().item()*8, grad_norm=norm.item(),
                logp_error=error, non_top=steps[:, 3].mean().item(), changed=steps[:, 4].mean().item(),
                entropy=steps[:, 5].mean().item())


def evaluate(job):
    seed, deal, sampled = job
    actor, p, enemies = players[seed]
    dev.players = {seed: ({"P": p, "large": actor}, enemies)}
    dev.sampled_deals = dev.DEALS if sampled else 0
    return dev.evaluate(deal)


def panel(pool, shared, nets, out, name, start, count, sampled):
    rows = [dict(deal=i, rows={}) for i in range(start, start+count)]
    for seed in SEEDS:
        shared.load_state_dict(nets[seed].state_dict())
        tasks = [(seed, r["deal"], sampled) for r in rows]
        for r, result in zip(rows, pool.map(evaluate, tasks), strict=True):
            if result["deal"] != r["deal"]:
                raise ValueError("Mismatched evaluation")
            r["rows"].update(result["rows"])
    metrics = {str(s): dev.differences(rows, str(s), "large") for s in SEEDS}
    metrics["combined"] = {k: np.mean([m[k] for m in metrics.values()], axis=0)
                           for k in metrics[str(SEEDS[0])]}
    result = {s: {k: dev.interval(v) for k, v in m.items()} for s, m in metrics.items()}
    write_json(out / f"{name}.json", dict(rows=rows, summary=result))
    print(name, "paired direct / fixed:", result["combined"]["direct"], result["combined"]["gain"], flush=True)
    return result


@contextmanager
def unattended(out):
    """One writer per experiment. Windows releases the lock and sleep request on exit."""
    with (out / "run.lock").open("a+b") as handle:
        handle.seek(0)
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            awake = ctypes.windll.kernel32.SetThreadExecutionState
            if not awake(0x80000001):
                print("Could not request wakefulness. Check Windows sleep settings.", flush=True)
        else:
            import fcntl
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            yield
        finally:
            if os.name == "nt":
                awake(0x80000000)


def run(args, out, backend=None):
    masks, hardware = topology(args.workers, args.affinity)
    use_cuda = torch.cuda.is_available() if args.device == "auto" else args.device == "cuda"
    device = torch.device("cuda" if use_cuda else "cpu")
    torch.set_num_threads(1 if use_cuda else 2)
    if use_cuda:
        torch.backends.cuda.matmul.allow_tf32 = False
        hardware["gpu"] = torch.cuda.get_device_name()
    hardware.update(device=str(device), torch=str(torch.__version__), numpy=np.__version__)
    batch = 16 if args.smoke else 64
    budget = args.hours * 3600
    nets, optimizers, sources = {}, {}, {}
    for seed in SEEDS:
        _, _, sources[seed] = setup(PARENT, seed, "S", TEMPERATURE)
        torch.manual_seed(seed)
        nets[seed] = Residual(args.width).to(device)
        optimizers[seed] = torch.optim.Adam(nets[seed].parameters(), lr=LR)
    shared = Residual(args.width).share_memory()
    if backend:
        hardware["rollout"] = backend.settings
    config = dict(version=1, width=args.width, parameters=sum(p.numel() for p in shared.parameters()),
                  temperature=TEMPERATURE, lr=LR, batch=batch, sources=sources, seeds=SEEDS,
                  smoke=args.smoke, train_start=TRAIN_START, extra_start=EXTRA_START)
    print("Hardware", hardware, "parameters", config["parameters"], "output", out, flush=True)
    path = out / "progress.pt"
    log, panels, elapsed, offset = [], {}, 0., 0
    if path.exists():
        state = torch.load(path, map_location="cpu", weights_only=True)
        log, panels, elapsed, offset = state["log"], state["panels"], state["seconds"], state["games"]
        if state["config"] != config or offset != len(log)*batch:
            raise ValueError("Incompatible progress.pt. Check input files and model width.")
        for seed in SEEDS:
            nets[seed].load_state_dict(state["nets"][seed])
            optimizers[seed].load_state_dict(state["optimizers"][seed])
        del state
        print("Resumed", offset, "games/seed,", round(elapsed), "training seconds", flush=True)

    def persist():
        data = dict(config=config, games=offset, seconds=elapsed, log=log, panels=panels,
                    nets={s: n.state_dict() for s, n in nets.items()},
                    optimizers={s: opt.state_dict() for s, opt in optimizers.items()})
        save(path, data)
        write_json(out / "status.json", dict(games_per_seed=offset, training_seconds=elapsed,
                   target_seconds=None if args.smoke else budget, hardware=hardware, latest=log[-1]))

    def finished():
        return offset >= 32 if args.smoke else elapsed >= budget

    ctx = get_context("spawn")
    assignments = ctx.Queue()
    for mask in masks:
        assignments.put(mask)
    initializer, initargs = initialize, (shared, assignments)
    if backend:
        initializer, initargs = backend.prepare(ctx, masks, shared, assignments, device, batch)
    with ProcessPoolExecutor(len(masks), mp_context=ctx, initializer=initializer,
                             initargs=initargs) as pool:
        while True:
            # Commit progress before evaluating. Interrupted panels restart from that snapshot.
            name = f"dev-{offset}"
            if (offset in STAGES or finished()) and name not in panels:
                save(out / f"{offset}.pt", dict(config=config, games=offset,
                                                nets={s: n.state_dict() for s, n in nets.items()}))
                panels[name] = panel(pool, shared, nets, out, name, dev.DEV_START,
                                     2 if args.smoke else dev.DEALS, True)
                persist()
            if finished():
                break
            row = {}
            start = perf_counter()
            if backend:
                row = backend.pair(pool, nets, optimizers, offset)
            else:
                for seed in SEEDS:
                    # Workers only read shared weights until every trajectory is returned.
                    shared.load_state_dict(nets[seed].state_dict())
                    jobs = list(deals(seed, offset, batch))
                    games = list(pool.map(play, jobs))
                    row[seed] = update(nets[seed], optimizers[seed], jobs, games, device)
            elapsed += perf_counter() - start
            offset += batch
            log.append(dict(games=offset, seconds=elapsed, metrics=row))
            if len(log) == 1 or offset % 512 == 0 or finished():
                persist()
                print(f"{offset} games/seed | {elapsed/3600:.3f} h | {2*offset/elapsed:.2f} games/s",
                      "entropy", [round(row[s]["entropy"], 3) for s in SEEDS], flush=True)

        final = f"final-{offset}"
        if final not in panels:
            panels[final] = panel(pool, shared, nets, out, final,
                                  dev.DEV_START if args.smoke else FINAL_START, 2 if args.smoke else 192, False)
            persist()
    assignments.close()
    if backend:
        backend.close()
    report = dict(config=config, hardware=hardware, games_per_seed=offset, training_seconds=elapsed,
                  updates_per_seed=len(log), panels=panels)
    write_json(out / "summary.json", report)
    write_json(out / "training.json", log)
    bundle = out / "results.zip"
    with atomic_output(bundle) as stream, ZipFile(stream, "w", ZIP_DEFLATED) as archive:
        for key in ("summary", "training", *panels):
            archive.write(out / f"{key}.json", f"{key}.json")
    print("DONE", bundle.resolve(), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hours", type=float, default=4.5, help="Cumulative training time across both seeds")
    parser.add_argument("--width", type=int, choices=(512, 1024, 1536), default=1024)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--affinity", choices=("auto", "p", "os"), default="auto")
    parser.add_argument("--workers", type=int, default=0, help="0 selects automatically")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if not math.isfinite(args.hours) or args.hours <= 0 or not 0 <= args.workers <= 64:
        parser.error("Expected positive hours and 0 to 64 workers")
    out = ROOT / (f"b24-large-{args.width}" + ("-smoke" if args.smoke else ""))
    out.mkdir(exist_ok=True, parents=True)
    with unattended(out):
        run(args, out)


if __name__ == "__main__":
    main()
