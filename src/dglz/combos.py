"""牌型识别与压制关系。

一个 Combo 只记 4 个量：类型、主点数、连段长度、张数。
比大小所需的信息全在这 4 个量里，不保留具体牌面。
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Optional, Sequence

import numpy as np

from .cards import MAX_CHAIN_IDX, N_RANKS

SINGLE = "single"
PAIR = "pair"
TRIPLE = "triple"
TRIPLE_PAIR = "triple_pair"
STRAIGHT = "straight"
CONSEC_PAIRS = "consec_pairs"
PLANE = "plane"
BOMB = "bomb"
ROCKET = "rocket"

TYPE_LIST = [SINGLE, PAIR, TRIPLE, TRIPLE_PAIR, STRAIGHT, CONSEC_PAIRS, PLANE, BOMB, ROCKET]
TYPE_INDEX = {t: i for i, t in enumerate(TYPE_LIST)}

TYPE_CN = {
    SINGLE: "单张",
    PAIR: "对子",
    TRIPLE: "三张",
    TRIPLE_PAIR: "三带二",
    STRAIGHT: "顺子",
    CONSEC_PAIRS: "连对",
    PLANE: "飞机",
    BOMB: "炸弹",
    ROCKET: "王炸",
}

RUN_TYPES = (STRAIGHT, CONSEC_PAIRS, PLANE)


@dataclass(frozen=True)
class Combo:
    type: str
    key: int              # 主点数下标（顺子取最大那张）
    length: int = 1       # 连段长度（几个点数），非连段恒为 1
    n: int = 1            # 张数

    def beats(self, other: Optional["Combo"]) -> bool:
        """self 能否压过 other。other 为 None 表示自己领出。"""
        if other is None:
            return True
        if self.type == ROCKET:
            return other.type != ROCKET
        if other.type == ROCKET:
            return False
        if self.type == BOMB and other.type != BOMB:
            return True
        if other.type == BOMB and self.type != BOMB:
            return False
        if self.type != other.type:
            return False
        if self.type == BOMB:                     # 先比点数，再比张数
            return (self.key, self.n) > (other.key, other.n)
        if self.length != other.length:           # 顺子/连对/飞机必须同长度
            return False
        return self.key > other.key

    def __str__(self) -> str:
        cn = TYPE_CN[self.type]
        return cn if self.length == 1 else f"{cn}{self.length}"


def _is_consecutive(idxs: Sequence[int], max_idx: int = MAX_CHAIN_IDX) -> bool:
    if not idxs:
        return False
    if idxs[-1] > max_idx:
        return False
    return all(b - a == 1 for a, b in zip(idxs, idxs[1:]))


@lru_cache(maxsize=200_000)
def _parse_bytes(raw: bytes) -> Optional[Combo]:
    counts = np.frombuffer(raw, dtype=np.int8)
    n = int(counts.sum())
    if n == 0:
        return None
    idxs = [i for i in range(N_RANKS) if counts[i] > 0]
    cs = [int(counts[i]) for i in idxs]

    # 王炸：2 小怪 + 2 大怪
    if idxs == [13, 14] and cs == [2, 2] and n == 4:
        return Combo(ROCKET, key=14, length=1, n=4)

    if len(idxs) == 1:
        c = cs[0]
        if c == 1:
            return Combo(SINGLE, key=idxs[0], n=1)
        if c == 2:
            return Combo(PAIR, key=idxs[0], n=2)
        if c == 3:
            return Combo(TRIPLE, key=idxs[0], n=3)
        return Combo(BOMB, key=idxs[0], n=c)

    if len(idxs) == 2 and sorted(cs) == [2, 3]:
        key = idxs[cs.index(3)]
        return Combo(TRIPLE_PAIR, key=key, n=5)

    if all(c == 1 for c in cs) and n >= 5 and _is_consecutive(idxs):
        return Combo(STRAIGHT, key=idxs[-1], length=len(idxs), n=n)

    if all(c == 2 for c in cs) and len(idxs) >= 3 and _is_consecutive(idxs):
        return Combo(CONSEC_PAIRS, key=idxs[-1], length=len(idxs), n=n)

    if all(c == 3 for c in cs) and len(idxs) >= 2 and _is_consecutive(idxs):
        return Combo(PLANE, key=idxs[-1], length=len(idxs), n=n)

    return None


def parse(move: np.ndarray) -> Optional[Combo]:
    """把动作计数向量解析成 Combo；非法牌型返回 None，pass 也返回 None。"""
    arr = np.ascontiguousarray(np.asarray(move, dtype=np.int8))
    if arr.shape != (N_RANKS,):
        raise ValueError(f"动作维度应为 {N_RANKS}，得到 {arr.shape}")
    return _parse_bytes(arr.tobytes())


def describe(move: np.ndarray) -> str:
    combo = parse(move)
    return "pass" if combo is None else str(combo)