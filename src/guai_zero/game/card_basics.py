from __future__ import annotations

from typing import NamedTuple, Mapping, Sequence, TypeAlias, TYPE_CHECKING
from types import MappingProxyType
from enum import Enum
from dataclasses import dataclass, InitVar, KW_ONLY, field
if TYPE_CHECKING:
    from .rule import BaseRuleSet


class Rank(str, Enum):
    THREE = "3"
    FOUR = "4"
    FIVE = "5"
    SIX = "6"
    SEVEN = "7"
    EIGHT = "8"
    NINE = "9"
    TEN = "10"
    JACK = "J"
    QUEEN = "Q"
    KING = "K"
    ACE = "A"
    TWO = "2"
    SMALL_JOKER = "SJ"
    BIG_JOKER = "BJ"

N_RANKS = len(Rank)
N_RANKS_NO_JOKERS = N_RANKS - 2  # Exclude small and big jokers

class Suit(Enum):
    SPADE = 0
    HEART = 1
    DIAMOND = 2
    CLUB = 3

SUIT_SYMBOLS: Mapping[Suit, str] = MappingProxyType({
    Suit.SPADE: "♠",
    Suit.HEART: "♥",
    Suit.DIAMOND: "♦",
    Suit.CLUB: "♣",
})

RANK_ORDER_DEFAULT: Mapping[Rank, int] = MappingProxyType({rank: i for i, rank in enumerate(Rank)})
RANK_ORDER_INV_DEFAULT: Mapping[int, Rank] = MappingProxyType({i: rank for i, rank in enumerate(Rank)})
# SUIT_DEFAULT_ORDER: Mapping[Suit, int] = MappingProxyType({suit: i for i, suit in enumerate(Suit)})

def card_canonical_order_index(card: Card):
    return (
        RANK_ORDER_DEFAULT[card.rank],
        -1 if card.suit is None else card.suit.value,
    )

class Card(NamedTuple):
    rank: Rank
    suit: Suit | None = None  # Jokers have no suit, or it's a suitless card

    def __repr__(self) -> str:
        suit_str = f"{SUIT_SYMBOLS[self.suit]}" if self.suit is not None else ""
        return f"{suit_str}{self.rank.value}"

DECK52 = tuple(
    Card(rank, suit) for rank in Rank if rank not in (Rank.SMALL_JOKER, Rank.BIG_JOKER) for suit in Suit
)

DECK54 = DECK52 + (Card(Rank.SMALL_JOKER), Card(Rank.BIG_JOKER))

SUITLESS_DECK52 = tuple(Card(rank) for rank in Rank if rank not in (Rank.SMALL_JOKER, Rank.BIG_JOKER) 
                        for _ in range(len(Suit)))

SUITLESS_DECK54 = SUITLESS_DECK52 + (Card(Rank.SMALL_JOKER), Card(Rank.BIG_JOKER))

Hand: TypeAlias = Sequence[Card]

def sort_hand(hand: list[Card], inplace=True) -> list[Card] | None:
    if inplace:
        hand.sort(key=card_canonical_order_index)
    else:
        return sorted(hand, key=card_canonical_order_index)

# @dataclass(frozen=True, slots=True)
# class Hand:
#     """A collection of cards."""
#     cards: tuple[Card, ...] | Sequence[Card]
#     _: KW_ONLY
#     sort: InitVar[bool] = False  # Whether to sort the cards upon initialization

#     def __post_init__(self, sort: bool):
#         if sort:
#             object.__setattr__(
#                 self,
#                 "cards",
#                 tuple(sorted(self.cards, key=card_canonical_order_index))
#             )

#     def __len__(self) -> int:
#         return len(self.cards)

#     def __iter__(self):
#         return iter(self.cards)

#     def __contains__(self, card: Card) -> bool:
#         return card in self.cards

#     def __repr__(self) -> str:
#         cards_str = " ".join(map(repr, self.cards))
#         return f"{type(self).__name__}({cards_str})"

"""Combo相关的基础定义。"""
class ComboType(str, Enum):
    SINGLE = "single"
    PAIR = "pair"
    TRIPLE = "triple"
    STRAIGHT = "straight"
    FLUSH = "flush"
    TRIPLE_PAIR = "triple_pair"
    QUAD_ONE = "quad_one"
    STRAIGHT_FLUSH = "straight_flush"
    QUINT = "quint"
    CONSEC_PAIRS = "consec_pairs"
    CONSEC_TRIPLETS = "consec_triples"
    BOMB = "bomb"

# @dataclass(frozen=True, slots=True)
# class Combo(Hand):
#     type: ComboType
#     key_rank: Rank

#     def can_beat(self, other_combo: Combo, *, rules: BaseRuleSet|None=None) -> bool:
#         rank_order_map: Mapping[Rank, int] = RANK_ORDER_DEFAULT
#         trump_type_hierarchy: Mapping[ComboType, int] | None = None
#         non_trump_type_hierarchy: Mapping[ComboType, int] | None = None
#         if rules is not None:
#             rank_order_map = rules.get_rank_order()
#             trump_type_hierarchy = rules.get_trump_type_hierarchy()
#             non_trump_type_hierarchy = rules.get_non_trump_type_hierarchy()

#         if self.type == other_combo.type:
#             return rank_order_map[self.key_rank] > rank_order_map[other_combo.key_rank]
#         else:
#             if trump_type_hierarchy is not None:
#                 self_trump_type = trump_type_hierarchy.get(self.type, -1)
#                 other_trump_type = trump_type_hierarchy.get(other_combo.type, -1)
#                 if self_trump_type != -1 or other_trump_type != -1: # at least one is trump
#                     # if self and other_combo are the same type of trump, already handled by the first if statement
#                     return self_trump_type > other_trump_type 
#             if non_trump_type_hierarchy is not None:
#                 self_non_trump_type = non_trump_type_hierarchy.get(self.type)
#                 other_non_trump_type = non_trump_type_hierarchy.get(other_combo.type)
#                 if self_non_trump_type is not None and other_non_trump_type is not None:
#                     return self_non_trump_type > other_non_trump_type
#             return False


if __name__ == "__main__":
    import timeit

    hand = []

    def with_list():
        hand.extend([Card(Rank.SMALL_JOKER)] * 10)

    def with_generator():
        hand.extend(Card(Rank.SMALL_JOKER) for _ in range(10))

    print(timeit.timeit(with_list, number=1_000_000))
    print(timeit.timeit(with_generator, number=1_000_000))
