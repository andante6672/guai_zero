from . import card_basics
from .card_basics import Rank, Suit, Card, Hand
from . import rule
from typing import TypeAlias, Mapping, Sequence
from dataclasses import dataclass

HandVector: TypeAlias = bytes # like np.array(dtype=np.uint8)

"""
Dense Suit-Rank Counts布局每个rank对应一个8bit单元，布局
CCHHDDSS

Sparse Rank Counts布局。每个rank对应一个8-bit单元。
bit布局高位 -> 低位
  7  6  5  4 | 3  2  1 | 0
 ┌──────────┬─────────┬───┐
 │   rank   │  count  │str│
 │  4 bits  │  3 bits │1b │
 └──────────┴─────────┴───┘
  rank[7:4]：rank level (0-14)
  count[3:1]：count (0-6，>=7) 110代表6张，111代表>=7
  straight[0]：是否存在以该 rank 为中间 rank 的五顺
"""
SUIT_INCREMENT = tuple(1 << (2 * suit.value) for suit in Suit) # spade+1,..., club+64
SUIT_COUNT_MASK = 0b11

def compress_hand(hand: Hand, rank_order: Mapping[Rank, int]) -> bytearray:
    counts = bytearray(card_basics.N_RANKS)
    for card in hand:
        rank_level = rank_order[card.rank]
        if card.rank == Rank.BIG_JOKER or card.rank == Rank.SMALL_JOKER:
            counts[rank_level] += 1
        else:
            assert card.suit is not None
            counts[rank_level] += SUIT_INCREMENT[card.suit.value]
    return counts

def decompress_hand(counts: Sequence[int],rank_order_inv: Mapping[int, Rank]) -> list[Card]:
    hand = []
    for rank_level, count in enumerate(counts):
        rank = rank_order_inv[rank_level]
        if rank == Rank.BIG_JOKER or rank == Rank.SMALL_JOKER:
            hand.extend(count*[Card(rank, None)])
        else:
            for suit in Suit:
                suit_cnt = (count >> (2 * suit.value)) & SUIT_COUNT_MASK
                hand.extend(suit_cnt*[Card(rank, suit)])
    return hand


def dense_count2sparse(counts: Sequence[int]):
    for rank_level, count in enumerate(counts):
        pass

def sparse_count2dense():
    pass


def compress_suity_counting_vector(suity_count: HandVector):
    """suity_count"""
    compressed = bytearray(card_basics.N_RANKS)
    for rank in range(card_basics.N_RANKS):
        suity_count[rank*4:(rank+1)*4]


@dataclass(frozen=True, slots=True)
class VectorCombo:
    cards: HandVector
    type: int
    key_rank: int

