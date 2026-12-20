"""对局状态。

状态是不可变的：apply() 返回新状态。明牌搜索里 4x15 的 int8 只有 60 字节，
copy-on-write 比增量状态更省心，也不容易写出"改到父节点"的隐蔽 bug。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from .cards import N_RANKS, hand_size
from .combos import BOMB, ROCKET, Combo, parse
from .moves import legal_moves
from .rules import RuleSet


@dataclass
class GameState:
    hands: np.ndarray                     # (4, 15) int8
    current: int = 0                      # 该谁出牌
    last: Optional[Combo] = None          # 需要压制的牌型
    last_move: Optional[np.ndarray] = None
    last_player: Optional[int] = None
    passes: int = 0                       # 连续 pass 数
    done: bool = False
    winner: Optional[int] = None
    history: list[tuple[int, np.ndarray]] = field(default_factory=list)

    # ---------- 基本查询 ----------
    def clone(self) -> "GameState":
        return GameState(
            hands=self.hands.copy(),
            current=self.current,
            last=self.last,
            last_move=None if self.last_move is None else self.last_move.copy(),
            last_player=self.last_player,
            passes=self.passes,
            done=self.done,
            winner=self.winner,
            history=list(self.history),
        )

    def is_terminal(self) -> bool:
        return self.done

    def team(self, player: Optional[int] = None) -> int:
        p = self.current if player is None else player
        return p % 2

    def sizes(self) -> np.ndarray:
        return self.hands.sum(axis=1)

    def bomb_count(self) -> int:
        """已经打出的炸弹/王炸数，作为特征和倍数用。"""
        n = 0
        for _, mv in self.history:
            c = parse(mv)
            if c is not None and c.type in (BOMB, ROCKET):
                n += 1
        return n

    def legal_moves(self, rules: RuleSet) -> list[np.ndarray]:
        if self.done:
            return []
        return legal_moves(self.hands[self.current], self.last, rules)

    # ---------- 状态转移 ----------
    def apply(self, move: np.ndarray, rules: RuleSet) -> "GameState":
        move = np.ascontiguousarray(np.asarray(move, dtype=np.int8))
        if move.shape != (N_RANKS,):
            raise ValueError(f"动作维度应为 {N_RANKS}")
        new = self.clone()
        p = self.current

        # pass
        if int(move.sum()) == 0:
            if new.last is None and not rules.allow_pass_when_leading:
                raise ValueError("领出时不能 pass")
            new.passes += 1
            new.history.append((p, move))
            if new.passes >= rules.n_players - 1:
                new.last = None
                new.last_move = None
                new.last_player = None
                new.passes = 0
            new.current = (p + 1) % rules.n_players
            return new

        hand = new.hands[p]
        if not bool(np.all(move <= hand)):
            raise ValueError("手里没有这些牌")
        combo = parse(move)
        if combo is None:
            raise ValueError("不是合法牌型")
        if new.last is not None and not combo.beats(new.last):
            raise ValueError(f"{combo} 压不住 {new.last}")

        hand -= move
        new.last = combo
        new.last_move = move
        new.last_player = p
        new.passes = 0
        new.history.append((p, move))

        if hand_size(hand) == 0:
            new.done = True
            new.winner = p
        new.current = (p + 1) % rules.n_players
        return new

    # ---------- 终局收益 ----------
    def returns(self) -> np.ndarray:
        """长度 4 的收益向量，赢方队伍 +1，输方 -1。"""
        out = np.zeros(rules_players(self), dtype=np.float32)
        if not self.done or self.winner is None:
            return out
        win_team = self.winner % 2
        for p in range(len(out)):
            out[p] = 1.0 if p % 2 == win_team else -1.0
        return out

    def value_for_current(self) -> float:
        """从"当前行动者"视角看这一局的价值。终局时行动者必然刚输。"""
        if not self.done or self.winner is None:
            return 0.0
        return 1.0 if (self.current % 2) == (self.winner % 2) else -1.0


def rules_players(state: GameState) -> int:
    return int(state.hands.shape[0])