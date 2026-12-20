from __future__ import annotations
from .card_basics import ComboType
from .hand_code import HandVector

from dataclasses import dataclass, field
from typing import Optional
import numpy as np


@dataclass(frozen=True, slots=True)
class GameState:
    hands: tuple[HandVector,...]
    active_players: tuple[int, ...]
    curr_player: int
    last_non_pass_player: int = -1 # 上一个打出需要压制的玩家
    last_combo_type: ComboType | None = None  # last_non_pass_player打的需要压制的牌型
    last_key_rank_level: int = -1 
    n_passes: int = 0                       # 连续 pass 数
    terminal: bool = False
    winner: Optional[int] = None
    history: list[tuple[int, np.ndarray]] = field(default_factory=list)

    # ---------- 基本查询 ----------
    # def clone(self) -> "GameState":
    #     return GameState(
    #         hands=self.hands.copy(),
    #         cur_player=self.cur_player,
    #         last=self.last,
    #         last_move=None if self.last_move is None else self.last_move.copy(),
    #         last_player=self.last_player,
    #         n_passes=self.n_passes,
    #         terminal=self.terminal,
    #         winner=self.winner,
    #         history=list(self.history),
    #     )

    def team(self, player: Optional[int] = None) -> int:
        p = self.curr_player if player is None else player
        return p % 2

    # def sizes(self) -> np.ndarray:
    #     return self.hands.sum(axis=1)

    def get_legal_moves(self):
        ...


@dataclass(frozen=True, slots=True)
class Action:
    combo_type: ComboType | None
    key_rank_level: int # key_rank的大小
    extra: tuple[int, ...] = () # 牌型的附加参数



