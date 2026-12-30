"""Compare a frozen six-hand teacher to a fixed observation-only opponent."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json
from multiprocessing import get_context
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from guai_zero.game import GameEngine, GamePlay, PASS
from guai_zero.game.combo_generator import get_legal_actions
from guai_zero.game.hand_code import RANK_TOTAL, patch_entries
from guai_zero.game.card_basics import N_RANKS_NO_JOKERS
from guai_zero.mcts import MCTS
from guai_zero.mcts.endgame import ExactEndgameSearch
from guai_zero.network import NetEvaluator, load_checkpoint

MODES = ("prior", "puct", "puct14")


def card_count(action):
    return sum(RANK_TOTAL[count] if rank < N_RANKS_NO_JOKERS else count
               for rank, count in patch_entries(action.cards))


def rule_choice(obs, actions):
    # Fixed opponent from experiment 27. Only public observations are available.
    best = min(actions, key=lambda action: (-card_count(action), action.key_rank_level))
    last = obs.last_non_pass_player
    if (card_count(best) < obs.sizes[obs.player] and PASS in actions
            and last >= 0 and last % 2 == obs.player % 2):
        return PASS
    return best


class ArenaEngine(GameEngine):
    def __init__(self):
        super().__init__()
        self.moves = lru_cache(maxsize=8192)(get_legal_actions)

    def get_legal_actions(self, state):
        if state.terminal:
            return []
        return self.moves(state.hands[state.curr_player], state.last_combo_type, state.last_key_rank_level)


def init_worker(checkpoint):
    global evaluator
    torch.set_num_threads(1)
    evaluator = NetEvaluator(load_checkpoint(checkpoint))


def prior_only(state, actions):
    return evaluator(state, actions)[0], 0.0


def play(seed, mode, team):
    env = GamePlay()
    env.engine = ArenaEngine()
    search = MCTS(env.engine, prior_only, n_sims=24, seed=seed)
    if mode == "puct14":
        search = ExactEndgameSearch(search, max_cards=14)
    state = env.reset(seed, leader=seed % 6)
    times = []
    counts = Counter()
    while not state.terminal:
        actions = env.get_legal_actions()
        if len(actions) == 1:
            action = actions[0]
        elif state.team() != team:
            action = rule_choice(env.observe(), actions)
        else:
            t0 = perf_counter()
            if mode == "prior":
                action = actions[int(np.argmax(prior_only(state, actions)[0]))]
            else:
                action = search.best_move(state)
            times.append(round(1000 * (perf_counter() - t0), 5))
            if PASS in actions and state.last_non_pass_player % 2 != team:
                counts["can_beat"] += 1
                counts["pass_on_opponent"] += int(action.is_pass)
        assert action in actions
        state = env.step(action)
    return dict(team=team, scores=state.scores, head=state.head,
                margin=state.scores[team] - state.scores[1-team], counts=counts,
                times_ms=times, proofs=getattr(search, "solved", 0))


def paired_deal(seed):
    offset = seed % len(MODES)
    return dict(seed=seed, pairs={mode: [play(seed, mode, t) for t in (0, 1)]
                                 for mode in MODES[offset:] + MODES[:offset]})


def summarize(rows):
    draws = np.random.default_rng(907).integers(len(rows), size=(10000, len(rows)))

    def estimate(values):
        lo, hi = np.percentile(values[draws].mean(axis=1), [2.5, 97.5])
        return [round(float(v), 4) for v in (values.mean(), lo, hi)]

    scores = {}
    report = {}
    for mode in MODES:
        games = [game for row in rows for game in row["pairs"][mode]]
        values = np.array([g["margin"] for g in games]).reshape(-1, 2).mean(axis=1)
        scores[mode] = values
        times = [t for g in games for t in g["times_ms"]]
        counts = sum((Counter(g["counts"]) for g in games), Counter())
        report[mode] = dict(margin_ci=estimate(values), margins=Counter(g["margin"] for g in games),
                            head=sum(g["team"] == g["head"] % 2 for g in games), games=len(games),
                            mean_ms=float(np.mean(times)), p95_ms=float(np.percentile(times, 95)),
                            decisions=len(times), counts=counts, proofs=sum(g["proofs"] for g in games))
    for mode, ref in (("puct", "prior"), ("puct14", "puct"), ("puct14", "prior")):
        report[f"{mode}_minus_{ref}"] = estimate(scores[mode] - scores[ref])
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    with ProcessPoolExecutor(args.workers, mp_context=get_context("spawn"), initializer=init_worker,
                             initargs=(args.checkpoint,)) as pool:
        for start in (36000, 36200):
            batch = []
            for row in pool.map(paired_deal, range(start, start + 48)):
                batch.append(row)
                if len(batch) % 8 == 0:
                    print(start, len(batch), flush=True)
            (args.out / f"pairs-{start}.json").write_text(json.dumps(batch) + "\n")
            rows.extend(batch)
    report = dict(checkpoint=str(args.checkpoint), first=summarize(rows[:48]),
                  second=summarize(rows[48:]), combined=summarize(rows))
    (args.out / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report["combined"])


if __name__ == "__main__":
    main()
