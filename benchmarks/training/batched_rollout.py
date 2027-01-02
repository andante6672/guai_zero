"""B2.5 cooperative CPU actors and a single bounded, versioned inference service."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
from queue import Empty
from time import perf_counter

import numpy as np
import torch

from benchmarks.training import large_policy as base
from guai_zero.encoder.features import CURRENT_SEATS, LAST_SEATS, N_FACES
from guai_zero.game import GameEngine
from guai_zero.game.action import PASS
from guai_zero.game.card_basics import N_RANKS_NO_JOKERS
from guai_zero.game.combo_generator import get_legal_actions
from guai_zero.game.rule import SIMPLE_TYPES
from guai_zero.network import load_checkpoint

# Larger sets and traces take the ordinary CPU / pickle path, never truncate actions.
CAPACITY = 4096


@lru_cache(maxsize=8192)
def rank_options(rank, packed, jokers, target):
    # Simple plays have a single natural rank, or contain only jokers. Reuse the
    # canonical generator and its ordering for each disjoint group.
    hand = bytearray(N_RANKS_NO_JOKERS)
    if rank >= 0:
        hand[rank] = packed
    moves = get_legal_actions(bytes(hand) + jokers, target, -1, cache_actions=True)
    return tuple(m for m in moves if not m.is_pass and (rank < 0 or m.cards[0] == rank))


def cached_moves(hand, target, level):
    if target not in SIMPLE_TYPES.values():
        return get_legal_actions(hand, target, level, cache_actions=True)
    jokers = hand[-2:]
    moves = []
    for rank in range(max(0, level+1), N_RANKS_NO_JOKERS):
        if hand[rank]:
            moves.extend(rank_options(rank, hand[rank], jokers, target))
    moves.extend(m for m in rank_options(-1, 0, jokers, target) if m.key_rank_level > level)
    moves.append(PASS)
    return moves


class CachedEngine(GameEngine):
    def __init__(self):
        super().__init__()
        self.moves = lru_cache(maxsize=512)(cached_moves)

    def get_legal_actions(self, state):
        if state.terminal:
            return []
        return self.moves(state.hands[state.curr_player], state.last_combo_type, state.last_key_rank_level)


class EncodedPlayer(base.Player):
    def scores(self, obs, moves):
        z, value, x, a = self.parent.scores(obs, moves, return_inputs=True)
        return z + self.net(x, a), value, x, a, z


def initialize(shared, assignments, buffers, channel):
    global memory, bus, fast
    base.initialize(shared, assignments)
    memory = tuple(t.numpy() for t in buffers)
    bus = channel
    fast = {s: EncodedPlayer(p.parent, shared) for s, (p, _, _) in base.players.items()}


def store_trace(index, game):
    reward, trace = game
    if trace is None or len(trace[1]) > CAPACITY:
        return game
    states, actions, bases, steps = trace
    memory[0][index, :len(actions)] = actions
    return reward, (states, len(actions), bases, steps)


def local_play(index_job):
    index, job = index_job
    seed = job[0]
    old = base.players[seed]
    base.players[seed] = fast[seed], *old[1:]
    try:
        return store_trace(index, base.play(job, CachedEngine))
    finally:
        base.players[seed] = old


def episode(job, slot, full):
    """Yield at most one inference per game. Only the owning process mutates this env."""
    seed, deal, team, opponent = job
    actor, _, enemies = base.players[seed]
    rng = np.random.default_rng([seed, deal, team])
    env = base.GamePlay()
    env.engine = CachedEngine()
    state = env.reset(deal, deal % 6)
    xs, actions, bases, steps = [], [], [], []
    _, states_buf, actions_buf, outputs = memory
    overflow = 0
    while not state.terminal:
        moves = env.get_legal_actions()
        n = len(moves)
        if n == 1:
            state = env.step(moves[0])
            continue
        obs = env.observe()
        own = obs.player % 2 == team
        if not own and (not full or opponent == "rule" or n > CAPACITY):
            state = env.step(enemies[opponent](obs, moves))
            continue
        if n > CAPACITY:
            overflow += 1
            z, _, x, a, frozen = fast[seed].scores(obs, moves)
        else:
            if full:
                x = torch.from_numpy(base.observation_features(obs))
                a = torch.from_numpy(base.action_features(moves))
            else:
                frozen, _, x, a = actor.parent.scores(obs, moves, return_inputs=True)
            states_buf[slot] = x.numpy()
            actions_buf[slot, :n] = a.numpy()
            yield n, "actor" if own else opponent
            if full:
                raw = torch.from_numpy(outputs[slot, 0, :n].copy())
                frozen = raw if not own and opponent == "history" else actor.parent.adjust_scores(obs, moves, raw)[0]
                if not own:
                    state = env.step(moves[int(frozen.softmax(0).argmax())])
                    continue
            z = frozen + torch.from_numpy(outputs[slot, 1, :n])
        step = base.sample(z, frozen, rng)
        xs.append(x.numpy())
        actions.append(a.numpy())
        bases.append(frozen.numpy())
        steps.append(step)
        state = env.step(moves[step[1]])
    env.engine.moves.cache_clear()
    return base.finish(env, team, xs, actions, bases, steps), overflow


@torch.inference_mode()
def lane_run(lane, slots, version, jobs, full):
    requests, replies, counter, stop = bus
    ready = deque(slots)
    active, pending, finished = {}, {}, []
    sequence = 0
    while ready or pending:
        if stop.is_set():
            raise RuntimeError("Inference service stopped")
        try:
            token = replies[lane].get(timeout=0 if ready else 1)
        except Empty:
            if not ready:
                continue
            slot = ready.popleft()
            with counter.get_lock():
                index = counter.value
                if index >= len(jobs):
                    requests.put((None, slot, 0, 0.))
                    continue
                counter.value += 1
            active[slot] = index, episode(jobs[index], slot, full)
        else:
            slot = token[2]
            if pending.pop(slot, None) != token:
                raise RuntimeError("Stale inference reply")
        index, game = active[slot]
        try:
            size, kind = next(game)
        except StopIteration as done:
            result, over = done.value
            finished.append((index, store_trace(index, result), over))
            del active[slot]
            ready.append(slot)
            continue
        sequence += 1
        token = (version, lane, slot, index, sequence)
        pending[slot] = token
        requests.put((token, size, kind, perf_counter()))
    return finished


def frozen_scores(model, states, actions, owner):
    """Flat PolicyValueNet logits including the parent checkpoint's context weights."""
    if (model.reveal or model.uses_remaining_hand or model.policy_bias.out_features != 1
            or model.pass_head is not None):
        raise ValueError("Unsupported frozen network for full batching. Use residual mode.")
    query = model.state_embedding(states).index_select(0, owner)
    keys = model.action_embedding(actions)
    logits = (keys * query).sum(-1) / model.hidden ** .5
    if model.context_weights is not None:
        last = states[:, LAST_SEATS]
        team = states[:, CURRENT_SEATS].argmax(1) % 2
        context = torch.where(last.any(1), 1 + (team != last.argmax(1) % 2).long(), 0)
        passed = actions[:, N_FACES]
        features = torch.stack((actions[:, :N_FACES].sum(-1) / 2,
                                actions[:, -1] - .5 * (1 - passed), passed), -1)
        logits = logits + (features * model.context_weights[context[owner]]).sum(-1)
    return logits + model.policy_bias(keys).squeeze(-1)


@torch.inference_mode()
def infer(net, frozen, buffers, requests, device):
    # Group by model role without padding to the longest legal move list.
    _, xs, actions, outputs = buffers
    for role in dict.fromkeys(q[2] for q in requests):
        group = [(token[2], size) for token, size, kind, _ in requests if role == kind]
        slots, lengths = zip(*group)
        states = xs[list(slots)].to(device)
        a = torch.cat([actions[i, :n] for i, n in group]).to(device)
        owner = torch.from_numpy(np.repeat(np.arange(len(group), dtype=np.int64), lengths)).to(device)
        values = {}
        if frozen:
            model = frozen["history" if role == "history" else "parent"]
            values[0] = frozen_scores(model, states, a, owner)
        if role == "actor":
            values[1] = net(states, a, owner)
        for column, scores in values.items():
            for slot, part in zip(slots, scores.cpu().split(lengths)):
                outputs[slot, column, :len(part)].copy_(part)


def next_batch(requests, pending, limit, action_limit, wait_ms, remaining, done):
    """The oldest submission sets the deadline. Drain already-ready work even at timeout."""
    batch, actions = [], 0
    while len(batch) < min(limit, remaining - len(done)):
        if pending:
            item = pending.popleft()
        else:
            left = batch[0][3] + wait_ms / 1000 - perf_counter() if batch else 1.
            try:
                item = requests.get(timeout=max(0., left))
            except Empty:
                break
        token, n, role, _ = item
        if token is None:
            done.add(n)
            continue
        if batch and actions + n > action_limit:
            pending.appendleft(item)
            break
        batch.append(item)
        actions += n
    return batch


class Backend:
    """One batch per seed. Inference sees only the current seed's read-only weights."""
    def __init__(self, mode="fast", contexts=64, limit=32, wait_ms=1., action_limit=8192,
                 overlap=True):
        self.settings = dict(mode=mode, contexts=contexts, limit=limit, wait_ms=wait_ms,
                             action_limit=action_limit, overlap=overlap)
        self.executor = None
        self.version = 0

    def prepare(self, ctx, masks, shared, assignments, device, batch, benchmark=False):
        self.benchmark = benchmark
        self.shared, self.device, self.batch = shared, device, batch
        self.workers = len(masks)
        self.bus = None
        self.buffers = [torch.empty(batch, CAPACITY, base.ACTION_DIM).share_memory_()]
        self.frozen = {}
        if benchmark or self.settings["mode"] in ("residual", "full"):
            count = batch if benchmark else min(self.settings["contexts"], batch)
            self.bus = (ctx.Queue(count), [ctx.Queue(count) for _ in masks], ctx.Value("i", 0), ctx.Event())
            self.buffers.extend(torch.empty(shape).share_memory_() for shape in (
                (count, base.STATE_DIM), (count, CAPACITY, base.ACTION_DIM), (count, 2, CAPACITY)))
        if benchmark or self.settings["mode"] == "full":
            meta = json.loads(base.PARENT.read_text(encoding="utf8"))
            history = load_checkpoint(Path(meta["history"].replace("\\", "/"))).to(device)
            for seed in base.SEEDS:
                p, _, _ = base.setup(base.PARENT, seed, "S", base.TEMPERATURE)
                self.frozen[seed] = dict(parent=p.model.to(device), history=history)
        return initialize, (shared, assignments, self.buffers, self.bus)

    def collect(self, pool, net, jobs):
        self.shared.load_state_dict(net.state_dict())
        mode = self.settings["mode"]
        if mode == "baseline":
            return list(pool.map(base.play, jobs)), {}
        if mode == "fast":
            results, stats = list(pool.map(local_play, enumerate(jobs))), {}
        else:
            results, stats = self.batched(pool, net, jobs)
        games = []
        fallback = 0
        for index, (reward, trace) in enumerate(results):
            if trace is not None:
                x, actions, z, steps = trace
                if isinstance(actions, int):
                    # The next independent seed may already be overwriting this buffer during backward.
                    actions = self.buffers[0][index, :actions].numpy().copy()
                else:
                    fallback += 1
                trace = (x, actions, z, steps)
            games.append((reward, trace))
        stats["oversize_traces"] = fallback
        return games, stats

    def batched(self, pool, net, jobs):
        requests, replies, counter, stop = self.bus
        counter.value = 0
        self.version += 1
        cfg = self.settings
        full = cfg["mode"] == "full"
        frozen = self.frozen[jobs[0][0]] if full else None
        count = min(cfg["contexts"], len(jobs))
        lanes = min(self.workers, count)
        futures = [pool.submit(lane_run, i, range(i, count, lanes), self.version, jobs, full)
                   for i in range(lanes)]
        done, pending = set(), deque()
        sizes, waits, service = [], [], 0.
        try:
            while len(done) < count:
                for f in futures:
                    if f.done():
                        f.result()
                batch = next_batch(requests, pending, cfg["limit"], cfg["action_limit"],
                                   cfg["wait_ms"], count, done)
                if not batch:
                    continue
                start = perf_counter()
                if any(q[0][0] != self.version for q in batch):
                    raise RuntimeError("Stale inference request")
                waits.extend((start-q[3])*1000 for q in batch)
                sizes.append(len(batch))
                infer(net, frozen, self.buffers, batch, self.device)
                for token, *_ in batch:
                    replies[token[1]].put(token)
                service += perf_counter()-start
            results = [None]*len(jobs)
            overflow = 0
            for f in futures:
                for index, game, over in f.result():
                    if results[index] is not None:
                        raise RuntimeError("Duplicate game")
                    results[index] = game
                    overflow += over
            if None in results:
                raise RuntimeError("Missing game")
        except BaseException:
            stop.set()
            raise
        stats = dict(requests=len(waits), batches=len(sizes), inference_s=service, oversize_moves=overflow,
                     batch_mean=float(np.mean(sizes)) if sizes else 0,
                     p95_wait_ms=float(np.percentile(waits, 95)) if waits else 0)
        return results, stats

    def pair(self, pool, nets, optimizers, offset):
        overlap = self.settings["overlap"]
        if overlap and not self.executor:
            self.executor = ThreadPoolExecutor(1)
        row = {}
        for seed in base.SEEDS:
            jobs = list(base.deals(seed, offset, self.batch))
            start = perf_counter()
            games, stats = self.collect(pool, nets[seed], jobs)
            stats["rollout_s"] = perf_counter()-start
            if self.benchmark:
                stats["trace_bytes"] = sum(x.nbytes for _, t in games if t for x in t)
                stats["fingerprints"] = [
                    (r, fingerprint(t) if t else None)
                    for r,t in games]
            if overlap and seed == base.SEEDS[0]:
                pending = self.executor.submit(timed_update, nets[seed], optimizers[seed], jobs, games, self.device)
                row[seed] = stats
            else:
                row[seed] = {**stats, **timed_update(nets[seed], optimizers[seed], jobs, games, self.device)}
        if overlap:
            row[base.SEEDS[0]].update(pending.result())
        return row

    def close(self):
        if self.executor:
            self.executor.shutdown()
        if self.bus:
            self.bus[0].close()
            for q in self.bus[1]:
                q.close()


def fingerprint(trace):
    states, actions, _, steps = trace
    digest = sha256(steps[:, :2].tobytes())
    digest.update(states)
    digest.update(actions)
    return digest.hexdigest()


def timed_update(*args):
    start = perf_counter()
    metrics = base.update(*args)
    if args[-1].type == "cuda":
        torch.cuda.synchronize()
    return dict(**metrics, update_s=perf_counter()-start)
