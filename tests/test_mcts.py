import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np

from dglz_sketch.cards import pretty
from dglz_sketch.evaluate import load_endgame
from dglz_sketch.mcts import MCTS
from dglz_sketch.policy import UniformEvaluator
from dglz_sketch.rules import DEFAULT_RULES

ROOT = os.path.join(os.path.dirname(__file__), "..")


def test_mcts_returns_distribution():
    state, _ = load_endgame(os.path.join(ROOT, "data/endgames/example_midgame.json"))
    mcts = MCTS(UniformEvaluator(DEFAULT_RULES), DEFAULT_RULES, n_sims=30, seed=0)
    moves, pi = mcts.run(state, add_noise=False)
    assert len(moves) == len(pi) and len(moves) > 0
    assert abs(float(pi.sum()) - 1.0) < 1e-5
    assert all(m.sum() >= 0 for m in moves)


def test_mcts_wins_last_card():
    state, _ = load_endgame(os.path.join(ROOT, "data/endgames/example_last_card.json"))
    mcts = MCTS(UniformEvaluator(DEFAULT_RULES), DEFAULT_RULES, n_sims=20, seed=0)
    move, _ = mcts.best_move(state)
    assert pretty(move) == "bj"          # 只有大怪能压 A，且一步走完

    nxt = state.apply(move, DEFAULT_RULES)
    assert nxt.is_terminal() and nxt.winner == 0


def test_mcts_finds_immediate_win():
    """构造一个"手里就剩一张，且能压住"的局面，搜索必须一眼看到。"""
    state, _ = load_endgame(os.path.join(ROOT, "data/endgames/example_last_card.json"))
    mcts = MCTS(UniformEvaluator(DEFAULT_RULES), DEFAULT_RULES, n_sims=10, seed=1)
    line, final = mcts.principal_variation(state)
    assert final.winner == 0
    assert len(line) == 1


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name)