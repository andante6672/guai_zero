"""特征编码。

状态 96 维、动作 28 维。数值都做了归一化，避免网络被"8 张同点"这种量级吓到。

moves_matrix 是向量化的：一次把 K 个候选动作全部编码成 (K, 28)，
搜索里每个节点只调一次，别在循环里反复 parse。
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

from .cards import IDX_A, IDX_BJ, IDX_SJ, MAX_CHAIN_IDX, N_RANKS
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
    TYPE_INDEX,
    Combo,
)
from .rules import DEFAULT_RULES, RuleSet
from .state import GameState

N_TYPES = len(TYPE_INDEX)

# 状态特征各段偏移
S_HANDS = 0        # 4 * 15 = 60
S_LAST = 60        # 15
S_LAST_TYPE = 75   # 9
S_LAST_KEY = 84    # 1
S_LAST_LEN = 85    # 1
S_CURRENT = 86     # 4
S_SIZES = 90       # 4
S_PASSES = 94      # 1
S_BOMBS = 95       # 1
STATE_DIM = 96

ACTION_DIM = 28


def state_features(state: GameState, reveal: bool = True) -> np.ndarray:
    """reveal=False 时把别家手牌置零，得到隐藏信息版的观测。"""
    out = np.zeros(STATE_DIM, dtype=np.float32)

    hands = state.hands.astype(np.float32) / 4.0
    if not reveal:
        hidden = hands.copy()
        hidden[:] = 0.0
        hidden[state.current] = hands[state.current]
        hands = hidden
    out[S_HANDS : S_HANDS + 4 * N_RANKS] = hands.reshape(-1)

    if state.last_move is not None:
        out[S_LAST : S_LAST + N_RANKS] = state.last_move.astype(np.float32) / 4.0
    if state.last is not None:
        out[S_LAST_TYPE + TYPE_INDEX[state.last.type]] = 1.0
        out[S_LAST_KEY] = state.last.key / 14.0
        out[S_LAST_LEN] = state.last.length / 12.0

    out[S_CURRENT + state.current] = 1.0
    out[S_SIZES : S_SIZES + 4] = state.sizes().astype(np.float32) / 27.0
    out[S_PASSES] = state.passes / 3.0
    out[S_BOMBS] = min(state.bomb_count(), 8) / 8.0
    return out


def moves_matrix(moves: Sequence[np.ndarray], rules: RuleSet = DEFAULT_RULES) -> np.ndarray:
    """把 K 个候选动作编码成 (K, 28)。顺序与输入一致。"""
    out = np.zeros((len(moves), ACTION_DIM), dtype=np.float32)
    k = len(moves)
    if k == 0:
        return out

    c = np.stack([np.asarray(m, dtype=np.float32) for m in moves])
    n = c.sum(axis=1)
    uniq = (c > 0).sum(axis=1)
    maxc = c.max(axis=1)

    is_rocket = (c[:, IDX_SJ] >= 2) & (c[:, IDX_BJ] >= 2) & (uniq == 2)
    is_single = (n == 1)
    is_pair = (n == 2) & (uniq == 1)
    is_triple = (n == 3) & (uniq == 1)
    is_bomb = (uniq == 1) & (n >= rules.bomb_min)
    is_tp = (uniq == 2) & (n == 5) & (maxc == 3)
    is_straight = (maxc == 1) & (n >= rules.min_straight) & ~is_rocket
    is_cp = (maxc == 2) & (uniq >= rules.min_consec_pairs)
    is_plane = (maxc == 3) & (uniq >= rules.min_plane) & ~is_tp

    type_idx = np.select(
        [is_rocket, is_bomb, is_tp, is_straight, is_cp, is_plane, is_triple, is_pair, is_single],
        [
            TYPE_INDEX[ROCKET],
            TYPE_INDEX[BOMB],
            TYPE_INDEX[TRIPLE_PAIR],
            TYPE_INDEX[STRAIGHT],
            TYPE_INDEX[CONSEC_PAIRS],
            TYPE_INDEX[PLANE],
            TYPE_INDEX[TRIPLE],
            TYPE_INDEX[PAIR],
            TYPE_INDEX[SINGLE],
        ],
        default=-1,
    )

    key = np.where(c > 0, np.arange(N_RANKS, dtype=np.float32), -1.0).max(axis=1)
    key = np.clip(key, 0, 14)

    is_run = is_straight | is_cp | is_plane
    length = np.where(is_run, uniq, 1.0)

    out[:, 0:N_RANKS] = c / 4.0
    valid = type_idx >= 0
    out[np.arange(k)[valid], 15 + type_idx[valid]] = 1.0
    out[:, 24] = key / 14.0
    out[:, 25] = length / 12.0
    out[:, 26] = n / 27.0
    out[:, 27] = (n == 0).astype(np.float32)
    return out


def combos_matrix(combos: Sequence[Combo]) -> np.ndarray:
    """调试用：直接把 Combo 对象编码成动作特征（无需牌面）。"""
    out = np.zeros((len(combos), ACTION_DIM), dtype=np.float32)
    for i, cb in enumerate(combos):
        out[i, 15 + TYPE_INDEX[cb.type]] = 1.0
        out[i, 24] = cb.key / 14.0
        out[i, 25] = cb.length / 12.0
        out[i, 26] = cb.n / 27.0
    return out