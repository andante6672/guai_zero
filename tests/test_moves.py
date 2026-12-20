import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np

from dglz_sketch.cards import counts_from_names
from dglz_sketch.combos import parse
from dglz_sketch.env import DGLZEnv
from dglz_sketch.moves import all_moves, legal_moves, moves_beating, validate
from dglz_sketch.rules import DEFAULT_RULES


def c(names):
    return counts_from_names(names)


def test_all_moves_valid():
    env = DGLZEnv(DEFAULT_RULES, seed=7)
    for _ in range(30):
        hand = env.random_deal()[0]
        moves = all_moves(hand, DEFAULT_RULES)
        assert len(moves) > 0
        validate(moves, None)
        # 每个动作都不能超出手牌，且不能被重复生成
        assert len({m.tobytes() for m in moves}) == len(moves)
        for m in moves:
            assert np.all(m <= hand)


def test_following_moves_valid():
    hand = c(["3", "3", "4", "5", "5", "5", "6", "7", "8", "9", "10"])
    for last in [
        parse(c(["4", "4"])),
        parse(c(["3", "4", "5", "6", "7"])),
        parse(c(["6", "6", "6", "7", "7"])),
        parse(c(["3"] * 4)),
        parse(c(["sj", "sj", "bj", "bj"])),
    ]:
        moves = moves_beating(hand, last, DEFAULT_RULES)
        validate(moves, last)


def test_pass_only_when_following():
    hand = c(["3", "4"])
    last = parse(c(["2"]))
    moves = legal_moves(hand, last, DEFAULT_RULES)
    assert len(moves) == 1 and int(moves[0].sum()) == 0   # 压不住，只能 pass

    lead = legal_moves(hand, None, DEFAULT_RULES)
    assert all(int(m.sum()) > 0 for m in lead)            # 领出不能 pass


def test_no_move_after_rocket():
    hand = c(["bj", "bj", "bj"])
    assert moves_beating(hand, parse(c(["sj", "sj", "bj", "bj"])), DEFAULT_RULES) == []


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name)