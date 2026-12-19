"""牌的表示：15 个点数位的计数向量。

大怪路子不看花色，两副牌里同点数的 8 张牌完全等价，所以一手牌就是
一个长度 15 的 int8 计数向量。所有比较、合并、去重都是数组运算。
"""

from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np

# 下标 -> 牌面
RANK_NAMES = ["3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K", "A", "2", "sj", "bj"]
NAME_TO_IDX = {n: i for i, n in enumerate(RANK_NAMES)}

N_RANKS = 15
IDX_3 = 0
IDX_A = 11
IDX_2 = 12
IDX_SJ = 13
IDX_BJ = 14

# 顺子/连对/飞机能用的最大点数（A），2 和怪不能连
MAX_CHAIN_IDX = IDX_A


def rank_name(idx: int) -> str:
    return RANK_NAMES[int(idx)]


def parse_card(name: str) -> int:
    s = str(name).strip()
    if s in NAME_TO_IDX:              # 3..10 / J / Q / K / A / 2 / sj / bj
        return NAME_TO_IDX[s]
    if s.upper() in NAME_TO_IDX:      # j / q / k / a
        return NAME_TO_IDX[s.upper()]
    low = s.lower()
    alias = {
        "s": "sj", "smalljoker": "sj", "small_joker": "sj", "小王": "sj", "小怪": "sj",
        "b": "bj", "bigjoker": "bj", "big_joker": "bj", "joker": "bj",
        "大王": "bj", "大怪": "bj",
    }
    if low in alias:
        return NAME_TO_IDX[alias[low]]
    raise ValueError(f"不认识的牌面: {name!r}，可用: {RANK_NAMES}")


def counts_from_names(names: Iterable[str]) -> np.ndarray:
    """['3','3','bj'] -> 计数向量。"""
    out = np.zeros(N_RANKS, dtype=np.int8)
    for n in names:
        out[parse_card(n)] += 1
    return out


def names_from_counts(counts: Sequence[int]) -> list[str]:
    out: list[str] = []
    for i, c in enumerate(counts):
        out.extend([RANK_NAMES[i]] * int(c))
    return out


def pretty(counts: Sequence[int]) -> str:
    names = names_from_counts(counts)
    return "pass" if not names else " ".join(names)


def full_deck(n_decks: int = 2) -> list[int]:
    """返回逐张的牌（点数下标列表），2 副 = 108 张。"""
    deck: list[int] = []
    for idx in range(IDX_2 + 1):          # 3..2 共 13 个点数
        deck.extend([idx] * (4 * n_decks))
    deck.extend([IDX_SJ] * n_decks)
    deck.extend([IDX_BJ] * n_decks)
    return deck


def deck_to_counts(deck: Iterable[int]) -> np.ndarray:
    out = np.zeros(N_RANKS, dtype=np.int8)
    for idx in deck:
        out[idx] += 1
    return out


def hand_size(counts: Sequence[int]) -> int:
    return int(np.asarray(counts).sum())


def contains(hand: np.ndarray, move: np.ndarray) -> bool:
    """手里是否有这些牌。int8 减法前必须校验，否则会静默回绕。"""
    return bool(np.all(np.asarray(move) <= np.asarray(hand)))