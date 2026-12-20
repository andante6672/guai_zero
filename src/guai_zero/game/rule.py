"""规则集：所有"桌上规矩"都收在这一个 dataclass 里。

改规矩只改这里的字段，不要散落到 combos / moves / state 里。
"""

from __future__ import annotations

from . import card_basics
from .card_basics import Rank, ComboType
from dataclasses import dataclass
from typing import Mapping
from types import MappingProxyType
from abc import abstractmethod, ABC

class BaseRuleSet(ABC):
    @abstractmethod
    def get_rank_order(self) -> Mapping[Rank, int]:
        """返回 rank 的大小顺序（越大越强）"""
        raise NotImplementedError

    @abstractmethod
    def get_trump_type_hierarchy(self) -> Mapping[ComboType, int] | None:
        """返回 trump 牌型的大小顺序（越大越强）"""
        raise NotImplementedError

    @abstractmethod
    def get_non_trump_type_hierarchy(self) -> Mapping[ComboType, int] | None:
        """返回非 trump 牌型的大小顺序（越大越强）"""
        raise NotImplementedError

    @abstractmethod
    def get_deal_params(self) -> dict:
        ...


@dataclass(frozen=True, slots=True)
class SuitlessDGLZRule(BaseRuleSet):
    # 牌与人数
    n_decks: int = 3
    n_players: int = 6
    team1: tuple[int, ...] = (0, 2, 4)
    team2: tuple[int, ...] = (1, 3, 5)
    team_of: Mapping[int, int] = MappingProxyType({0: 1, 2: 1, 4: 1,  # team1
                                                   1: 2, 3: 2, 5: 2})  # team2

    # 牌型规则
    legal_combos: tuple[ComboType, ...] = (ComboType.SINGLE, ComboType.PAIR, ComboType.TRIPLE, 
                                           ComboType.STRAIGHT, ComboType.TRIPLE_PAIR, ComboType.QUAD_ONE, ComboType.QUINT)
    combo5_hierarchy: Mapping[ComboType, int] = MappingProxyType({
        ComboType.STRAIGHT: 0,
        ComboType.TRIPLE_PAIR: 1,
        ComboType.QUAD_ONE: 2,
        ComboType.QUINT: 3,
    })
    rank_order: Mapping[Rank, int] = card_basics.RANK_ORDER_DEFAULT

    def get_rank_order(self) -> Mapping[Rank, int]:
        return self.rank_order

    def get_trump_type_hierarchy(self) -> Mapping[ComboType, int] | None:
        return None

    def get_non_trump_type_hierarchy(self) -> Mapping[ComboType, int]:
        return self.combo5_hierarchy

    def get_deal_params(self) -> dict:
        return {'n_decks': self.n_decks, 'n_piles': self.n_players}