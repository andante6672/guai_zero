import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np

from dglz_sketch.cards import counts_from_names
from dglz_sketch.encode import ACTION_DIM, STATE_DIM, moves_matrix, state_features
from dglz_sketch.env import DGLZEnv
from dglz_sketch.rules import DEFAULT_RULES


def test_random_games_finish():
    env = DGLZEnv(DEFAULT_RULES, seed=3)
    rng = np.random.default_rng(3)
    total0 = None
    for _ in range(30):
        state = env.reset()
        total0 = int(state.hands.sum())
        plies = 0
        while not state.is_terminal():
            moves = state.legal_moves(DEFAULT_RULES)
            assert moves, "非终局却没有合法动作"
            mv = moves[int(rng.integers(len(moves)))]
            state = state.apply(mv, DEFAULT_RULES)
            env.check(state)
            assert int(state.hands.sum()) <= total0
            plies += 1
            assert plies < 2000
        assert state.winner is not None
        assert state.hands[state.winner].sum() == 0


def test_returns_and_value():
    env = DGLZEnv(DEFAULT_RULES, seed=5)
    state = env.reset()
    rng = np.random.default_rng(5)
    while not state.is_terminal():
        moves = state.legal_moves(DEFAULT_RULES)
        state = state.apply(moves[int(rng.integers(len(moves)))], DEFAULT_RULES)

    r = state.returns()
    win_team = state.winner % 2
    assert set(np.unique(r)) <= {-1.0, 1.0}
    for p in range(4):
        assert r[p] == (1.0 if p % 2 == win_team else -1.0)
    assert state.value_for_current() == -1.0   # 终局时该行动的是输家


def test_encode_dims():
    env = DGLZEnv(DEFAULT_RULES, seed=9)
    state = env.reset()
    f = state_features(state)
    assert f.shape == (STATE_DIM,)
    assert np.isfinite(f).all()

    moves = state.legal_moves(DEFAULT_RULES)
    mat = moves_matrix(moves, DEFAULT_RULES)
    assert mat.shape == (len(moves), ACTION_DIM)
    assert (mat >= 0).all() and (mat <= 1).all()

    hidden = state_features(state, reveal=False)
    assert hidden[0:60].sum() < f[0:60].sum()   # 别家手牌被置零


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name)