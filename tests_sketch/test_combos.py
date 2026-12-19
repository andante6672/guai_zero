import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np

from dglz_sketch.cards import counts_from_names
from dglz_sketch.combos import (
    BOMB,
    CONSEC_PAIRS,
    PAIR,
    PLANE,
    ROCKET,
    SINGLE,
    STRAIGHT,
    TRIPLE,
    TRIPLE_PAIR,
    parse,
)


def c(names):
    return counts_from_names(names)


def test_basic_types():
    assert parse(c(["3"])).type == SINGLE
    assert parse(c(["3", "3"])).type == PAIR
    assert parse(c(["3", "3", "3"])).type == TRIPLE
    tp = parse(c(["3", "3", "3", "4", "4"]))
    assert tp.type == TRIPLE_PAIR and tp.key == 0
    b = parse(c(["3"] * 4))
    assert b.type == BOMB and b.n == 4
    assert parse(c(["sj", "sj", "bj", "bj"])).type == ROCKET


def test_chains():
    s = parse(c(["3", "4", "5", "6", "7"]))
    assert s.type == STRAIGHT and s.length == 5 and s.key == 4
    cp = parse(c(["3", "3", "4", "4", "5", "5"]))
    assert cp.type == CONSEC_PAIRS and cp.length == 3
    pl = parse(c(["3", "3", "3", "4", "4", "4"]))
    assert pl.type == PLANE and pl.length == 2


def test_illegal():
    assert parse(c(["3", "3", "4"])) is None          # 三带一，本规则不认
    assert parse(c(["J", "Q", "K", "A", "2"])) is None  # 顺子不能带 2
    assert parse(c(["3", "4", "5", "6"])) is None       # 顺子不足 5 张
    assert parse(c(["3", "3", "4", "4"])) is None       # 连对不足 3 对
    assert parse(np.zeros(15, dtype=np.int8)) is None   # pass


def test_beats():
    pair4, pair5 = parse(c(["4", "4"])), parse(c(["5", "5"]))
    assert pair5.beats(pair4) and not pair4.beats(pair5)

    bomb = parse(c(["3"] * 4))
    assert bomb.beats(pair5)                          # 炸弹压普通牌型
    assert not pair5.beats(bomb)

    rocket = parse(c(["sj", "sj", "bj", "bj"]))
    assert rocket.beats(bomb) and not bomb.beats(rocket)

    s5 = parse(c(["3", "4", "5", "6", "7"]))
    s6 = parse(c(["4", "5", "6", "7", "8", "9"]))
    assert not s6.beats(s5)                           # 顺子必须同长度

    big_s5 = parse(c(["4", "5", "6", "7", "8"]))
    assert big_s5.beats(s5)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name)