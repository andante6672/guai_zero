"""DGLZ ranking, wildcard normalization, and six-seat scoring."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Mapping

from .card_basics import ComboType, N_RANKS_NO_JOKERS, RANK_ORDER_DEFAULT, Rank
from .hand_code import CardPatch, RANK_TOTAL, SUIT_COUNTS, patch_entries

C = ComboType
FIVE_TYPES = (C.STRAIGHT, C.FLUSH, C.TRIPLE_PAIR, C.QUAD_ONE, C.STRAIGHT_FLUSH, C.QUINT)
SIMPLE_TYPES = {1: C.SINGLE, 2: C.PAIR, 3: C.TRIPLE}
COMBO_SIZE = MappingProxyType({**{combo: n for n, combo in SIMPLE_TYPES.items()},
                               **dict.fromkeys(FIVE_TYPES, 5)})
FIVE_HIERARCHY = MappingProxyType({combo: index for index, combo in enumerate(FIVE_TYPES)})
ACE_INDEX = RANK_ORDER_DEFAULT[Rank.ACE]
NATURAL_SEQUENCE = (ACE_INDEX, RANK_ORDER_DEFAULT[Rank.TWO], *range(ACE_INDEX + 1))
STRAIGHT_WINDOWS = tuple(NATURAL_SEQUENCE[i:i + 5] for i in range(10))
STRAIGHT_MASKS = tuple(sum(1 << rank for rank in window) for window in STRAIGHT_WINDOWS)
TERMINAL_POINTS = MappingProxyType({(False, 3): 8, (False, 2): 5, (False, 1): 3,
                                   (True, 1): 1, (True, 2): 0})


class BaseRuleSet(ABC):
    @abstractmethod
    def get_rank_order(self) -> Mapping[Rank, int]:
        ...

    @abstractmethod
    def get_trump_type_hierarchy(self) -> Mapping[ComboType, int] | None:
        ...

    @abstractmethod
    def get_non_trump_type_hierarchy(self) -> Mapping[ComboType, int]:
        ...

    @abstractmethod
    def get_deal_params(self) -> dict:
        ...


# Preserve the previous suitless rule as a stand-alone compatibility rule.
@dataclass(frozen=True, slots=True)
class SuitlessDGLZRule(BaseRuleSet):
    n_decks: int = 3
    n_players: int = 6
    team1: tuple[int, ...] = (0, 2, 4)
    team2: tuple[int, ...] = (1, 3, 5)
    team_of: Mapping[int, int] = field(default_factory=lambda: MappingProxyType(
        {0: 1, 2: 1, 4: 1, 1: 2, 3: 2, 5: 2}))
    legal_combos: tuple[ComboType, ...] = (C.SINGLE, C.PAIR, C.TRIPLE, C.STRAIGHT,
                                         C.TRIPLE_PAIR, C.QUAD_ONE, C.QUINT)
    combo5_hierarchy: Mapping[ComboType, int] = field(default_factory=lambda: MappingProxyType(
        {C.STRAIGHT: 0, C.TRIPLE_PAIR: 1, C.QUAD_ONE: 2, C.QUINT: 3}))
    rank_order: Mapping[Rank, int] = field(default_factory=lambda: RANK_ORDER_DEFAULT)

    def get_rank_order(self) -> Mapping[Rank, int]:
        return self.rank_order

    def get_trump_type_hierarchy(self) -> None:
        return None

    def get_non_trump_type_hierarchy(self) -> Mapping[ComboType, int]:
        return self.combo5_hierarchy

    def get_deal_params(self) -> dict:
        return {"n_decks": self.n_decks, "n_piles": self.n_players}


@dataclass(frozen=True, slots=True)
class DGLZRule(BaseRuleSet):
    """Six seats, three decks, fixed rank order."""
    n_decks = 3
    n_players = 6
    straight_windows = STRAIGHT_WINDOWS
    straight_masks = STRAIGHT_MASKS

    def get_rank_order(self) -> Mapping[Rank, int]:
        return RANK_ORDER_DEFAULT

    def get_trump_type_hierarchy(self) -> None:
        return None

    def get_non_trump_type_hierarchy(self) -> Mapping[ComboType, int]:
        return FIVE_HIERARCHY

    def get_deal_params(self) -> dict:
        return {"n_decks": self.n_decks, "n_piles": self.n_players}

    @staticmethod
    def beats(
        combo: ComboType, level: int, target: ComboType | None, target_level: int,
    ) -> bool:
        if target is None:
            return True
        if combo == target:
            return level > target_level
        return combo in FIVE_HIERARCHY and target in FIVE_HIERARCHY and (
            FIVE_HIERARCHY[combo] > FIVE_HIERARCHY[target]
        )

    def classify(self, patch: CardPatch) -> tuple[ComboType, int] | None:
        ordinary = []
        jokers = 0
        small_jokers = 0
        suit_mask = 0
        for rank, packed in patch_entries(patch):
            if rank >= N_RANKS_NO_JOKERS:
                jokers += packed
                if rank == N_RANKS_NO_JOKERS:
                    small_jokers = packed
            else:
                ordinary.append((rank, RANK_TOTAL[packed]))
                for suit, count in enumerate(SUIT_COUNTS[packed]):
                    if count:
                        suit_mask |= 1 << suit
        size = jokers + sum(count for _, count in ordinary)
        if size not in (1, 2, 3, 5):
            return None
        if not ordinary:
            combo = C.QUINT if size == 5 else SIMPLE_TYPES[size]
            return combo, N_RANKS_NO_JOKERS + int(not small_jokers)
        if size < 5:
            return (SIMPLE_TYPES[size], ordinary[0][0]) if len(ordinary) == 1 else None

        if len(ordinary) == 1:
            return C.QUINT, ordinary[0][0]
        flush = suit_mask.bit_count() == 1
        straight = None
        if len(ordinary) == size - jokers:
            ranks = sum(1 << rank for rank, _ in ordinary)
            straight = next((level for level, window in enumerate(self.straight_masks)
                             if window & ranks == ranks), None)
        if flush and straight is not None:
            return C.STRAIGHT_FLUSH, straight
        if len(ordinary) == 2:
            for rank, count in ordinary:
                if count <= 4 and size - jokers - count <= 1:
                    return C.QUAD_ONE, rank
            for rank, count in ordinary:
                if count <= 3 and size - jokers - count <= 2:
                    return C.TRIPLE_PAIR, rank
        if flush:
            return C.FLUSH, ordinary[-1][0]
        if straight is not None:
            return C.STRAIGHT, straight
        return None

    @staticmethod
    def score(head: int, active_players: tuple[int, ...]) -> tuple[int, int] | None:
        alive = tuple(seat for seat in active_players if seat != -1)
        remaining_teams = {seat % 2 for seat in alive}
        if len(remaining_teams) != 1:
            return None
        team = head % 2
        points = TERMINAL_POINTS[(team in remaining_teams, len(alive))]
        return (points, 0) if team == 0 else (0, points)


DEFAULT_RULES = DGLZRule()
