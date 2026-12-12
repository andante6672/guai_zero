"""规则集：所有"桌上规矩"都收在这一个 dataclass 里。

改规矩只改这里的字段，不要散落到 combos / moves / state 里。
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class RuleSet:
    # 牌与人数
    n_decks: int = 2                 # 2 副 = 108 张
    n_players: int = 4               # 4 人，对家队友

    # 牌型门槛
    min_straight: int = 5            # 顺子张数下限
    min_consec_pairs: int = 3        # 连对个数下限
    min_plane: int = 2               # 飞机三张组数下限
    bomb_min: int = 4                # 同点几张起算炸弹

    # 王炸构成：True 表示必须 2 小怪 + 2 大怪
    rocket_needs_all_jokers: bool = True

    # 领出时不允许 pass
    allow_pass_when_leading: bool = False

    def __post_init__(self) -> None:
        if self.n_players != 4:
            raise ValueError("当前骨架只实现了 4 人两队；改人数需同时改 state/mcts 的视角翻转逻辑")
        if self.n_decks < 1:
            raise ValueError("n_decks 至少为 1")
        if self.min_straight < 2 or self.min_consec_pairs < 2 or self.min_plane < 2:
            raise ValueError("连段门槛不合法")

    # ---- 派生量 ----
    @property
    def total_cards(self) -> int:
        return (13 * 4 * self.n_decks) + 2 * self.n_decks

    @property
    def hand_size(self) -> int:
        return self.total_cards // self.n_players

    def team_of(self, player: int) -> int:
        """0/2 一队，1/3 一队。相邻座位永远是对手，MCTS 备份依赖这一点。"""
        return player % 2

    def teammates(self, player: int) -> list[int]:
        return [p for p in range(self.n_players) if p != player and self.team_of(p) == self.team_of(player)]


DEFAULT_RULES = RuleSet()