from .hand_code import HandVector
from .card_basics import ComboType
from dataclasses import dataclass


"""
rank和rank_level的区别
"""
@dataclass(frozen=True, slots=True)
class GameState:
    hands: tuple[HandVector,...] # dense suit-rank counts
    active_players: tuple[int, ...] # (0,-1,2,3,-1,5) try this
    curr_player: int
    last_non_pass_player: int = -1 # 上一个打出需要压制的玩家
    last_combo_type: ComboType | None = None  # last_non_pass_player打的需要压制的牌型
    last_key_rank_level: int = -1 
    n_passes: int = 0                       # 连续 pass 数
    terminal: bool = False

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