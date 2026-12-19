"""合法动作生成。

两套逻辑：
  all_moves(hand, rules)            —— 领出，枚举手里所有能出的牌型
  moves_beating(hand, last, rules)  —— 跟牌，只生成"同型同长且更大"或炸弹/王炸

动作用"计数向量去重"，同一手牌的不同花色组合天然算同一个动作。
"""

from __future__ import annotations

from typing import Iterable

import numpy as np

from .cards import IDX_BJ, IDX_SJ, MAX_CHAIN_IDX, N_RANKS
from .combos import (
    BOMB,
    CONSEC_PAIRS,
    PAIR,
    PLANE,
    ROCKET,
    SINGLE,
    STRAIGHT,
    TRIPLE,
    TRIPLE_PAIR,
    Combo,
    parse,
)
from .rules import RuleSet


def _move(spec: dict[int, int]) -> np.ndarray:
    out = np.zeros(N_RANKS, dtype=np.int8)
    for idx, c in spec.items():
        out[idx] = c
    return out


def _runs(hand: np.ndarray, need: int, min_len: int) -> list[tuple[int, int]]:
    """手里能组成的连续段：返回 (起点, 长度)，每个长度都单独算一个动作。"""
    out: list[tuple[int, int]] = []
    start = 0
    while start <= MAX_CHAIN_IDX:
        if hand[start] < need:
            start += 1
            continue
        end = start
        while end + 1 <= MAX_CHAIN_IDX and hand[end + 1] >= need:
            end += 1
        span = end - start + 1
        for length in range(min_len, span + 1):
            for off in range(0, span - length + 1):
                out.append((start + off, length))
        start = end + 1
    return out


def _bombs(hand: np.ndarray, rules: RuleSet) -> list[np.ndarray]:
    out: list[np.ndarray] = []
    for idx in range(N_RANKS):
        c = int(hand[idx])
        for size in range(rules.bomb_min, c + 1):
            out.append(_move({idx: size}))
    return out


def _rocket(hand: np.ndarray, rules: RuleSet) -> list[np.ndarray]:
    if rules.rocket_needs_all_jokers and hand[IDX_SJ] >= 2 and hand[IDX_BJ] >= 2:
        return [_move({IDX_SJ: 2, IDX_BJ: 2})]
    return []


def all_moves(hand: np.ndarray, rules: RuleSet) -> list[np.ndarray]:
    """领出：枚举手里所有合法牌型。"""
    hand = np.asarray(hand, dtype=np.int8)
    out: dict[bytes, np.ndarray] = {}

    def add(m: np.ndarray) -> None:
        out[m.tobytes()] = m

    for idx in range(N_RANKS):
        c = int(hand[idx])
        if c >= 1:
            add(_move({idx: 1}))
        if c >= 2:
            add(_move({idx: 2}))
        if c >= 3:
            add(_move({idx: 3}))

    for m in _bombs(hand, rules):
        add(m)
    for m in _rocket(hand, rules):
        add(m)

    # 三带二
    for t in range(N_RANKS):
        if hand[t] < 3:
            continue
        for p in range(N_RANKS):
            if p != t and hand[p] >= 2:
                add(_move({t: 3, p: 2}))

    # 顺子 / 连对 / 飞机
    for start, length in _runs(hand, 1, rules.min_straight):
        add(_move({i: 1 for i in range(start, start + length)}))
    for start, length in _runs(hand, 2, rules.min_consec_pairs):
        add(_move({i: 2 for i in range(start, start + length)}))
    for start, length in _runs(hand, 3, rules.min_plane):
        add(_move({i: 3 for i in range(start, start + length)}))

    return list(out.values())


def _same_type(hand: np.ndarray, last: Combo, rules: RuleSet) -> list[np.ndarray]:
    """构造与上家同型、同长、点数更大的动作。"""
    out: list[np.ndarray] = []
    t = last.type

    if t in (SINGLE, PAIR, TRIPLE):
        need = {SINGLE: 1, PAIR: 2, TRIPLE: 3}[t]
        for idx in range(last.key + 1, N_RANKS):
            if hand[idx] >= need:
                out.append(_move({idx: need}))
        return out

    if t == TRIPLE_PAIR:
        for tri in range(N_RANKS):
            if tri <= last.key or hand[tri] < 3:
                continue
            for pair in range(N_RANKS):
                if pair != tri and hand[pair] >= 2:
                    out.append(_move({tri: 3, pair: 2}))
        return out

    if t in (STRAIGHT, CONSEC_PAIRS, PLANE):
        need = {STRAIGHT: 1, CONSEC_PAIRS: 2, PLANE: 3}[t]
        length = last.length
        for start, ln in _runs(hand, need, length):
            if ln != length:
                continue
            if start + length - 1 > last.key:
                out.append(_move({i: need for i in range(start, start + length)}))
        return out

    return out


def moves_beating(hand: np.ndarray, last: Combo, rules: RuleSet) -> list[np.ndarray]:
    """跟牌：同型压制 + 炸弹 + 王炸。"""
    hand = np.asarray(hand, dtype=np.int8)
    if last.type == ROCKET:
        return []

    out: dict[bytes, np.ndarray] = {}

    def add(m: np.ndarray) -> None:
        out[m.tobytes()] = m

    for m in _same_type(hand, last, rules):
        add(m)

    if last.type == BOMB:
        for idx in range(N_RANKS):
            for size in range(rules.bomb_min, int(hand[idx]) + 1):
                if Combo(BOMB, key=idx, n=size).beats(last):
                    add(_move({idx: size}))
    else:
        for m in _bombs(hand, rules):
            add(m)

    for m in _rocket(hand, rules):
        add(m)

    return list(out.values())


PASS = np.zeros(N_RANKS, dtype=np.int8)


def legal_moves(hand: np.ndarray, last: Combo | None, rules: RuleSet) -> list[np.ndarray]:
    """跟牌时 pass 永远合法（哪怕能压住也可以选择不压），所以动作里总有它。"""
    if int(np.asarray(hand).sum()) == 0:
        return []
    if last is None:
        return all_moves(hand, rules)
    return moves_beating(hand, last, rules) + [PASS]


def canonical_key(move: np.ndarray) -> bytes:
    return np.ascontiguousarray(np.asarray(move, dtype=np.int8)).tobytes()


def validate(candidates: Iterable[np.ndarray], last: Combo | None) -> None:
    """调试用：确认生成的动作全部合法且都能压住上家（pass 除外）。"""
    for m in candidates:
        if int(np.asarray(m).sum()) == 0:
            assert last is not None, "领出时生成了 pass"
            continue
        combo = parse(m)
        assert combo is not None, f"生成了非法牌型: {m}"
        if last is not None:
            assert combo.beats(last), f"生成的动作压不住上家: {combo} vs {last}"