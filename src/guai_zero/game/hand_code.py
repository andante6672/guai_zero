"""Exact suit-rank counts and derived sparse rank units."""
from dataclasses import dataclass
from typing import Mapping, Sequence, TypeAlias

from .card_basics import (
    Card, Hand, N_RANKS, N_RANKS_NO_JOKERS, RANK_ORDER_DEFAULT,
    RANK_ORDER_INV_DEFAULT, Rank, Suit,
)

HandVector: TypeAlias = bytes
# Sparse patches store alternating (rank index, packed count) bytes.
CardPatch: TypeAlias = bytes
EMPTY_HAND = bytes(N_RANKS)
SUIT_COUNT_MASK = 0b11
SUIT_INCREMENT = tuple(1 << (2 * suit.value) for suit in Suit)
SUIT_COUNTS = tuple(tuple((value >> (2 * suit.value)) & SUIT_COUNT_MASK for suit in Suit)
                    for value in range(256))
RANK_TOTAL = tuple(map(sum, SUIT_COUNTS))
JOKERS = (Rank.SMALL_JOKER, Rank.BIG_JOKER)


def compress_hand(hand: Hand, rank_order: Mapping[Rank, int] = RANK_ORDER_DEFAULT) -> HandVector:
    """One byte per rank, with ordinary ranks laid out as CCDDHHSS."""
    counts = bytearray(N_RANKS)
    for card in hand:
        rank_index = rank_order[card.rank]
        if card.rank in JOKERS:
            if card.suit is not None or counts[rank_index] == 3:
                raise ValueError(f"Invalid joker inventory: {card!r}")
            counts[rank_index] += 1
        else:
            if not isinstance(card.suit, Suit):
                raise ValueError("Ordinary cards require a suit")
            suit_index = card.suit.value
            if SUIT_COUNTS[counts[rank_index]][suit_index] == 3:
                raise ValueError(f"More than three copies of {card!r}")
            counts[rank_index] += SUIT_INCREMENT[suit_index]
    return bytes(counts)


def decompress_hand(
    counts: Sequence[int], rank_order_inv: Mapping[int, Rank] = RANK_ORDER_INV_DEFAULT,
) -> list[Card]:
    if len(counts) != N_RANKS:
        raise ValueError("A dense hand must have 15 ranks")
    hand = []
    for rank_index, count in enumerate(counts):
        rank = rank_order_inv[rank_index]
        if not 0 <= count <= (3 if rank in JOKERS else 255):
            raise ValueError("Invalid dense count")
        if rank in JOKERS:
            hand.extend([Card(rank)] * count)
        else:
            for suit, copies in zip(Suit, SUIT_COUNTS[count]):
                hand.extend([Card(rank, suit)] * copies)
    return hand


def rank_counts(hand: HandVector) -> tuple[int, ...]:
    return tuple(RANK_TOTAL[count] for count in hand[:N_RANKS_NO_JOKERS]) + tuple(hand[-2:])


def hand_size(hand: HandVector) -> int:
    return sum(rank_counts(hand))


def dense_count2sparse(
    counts: HandVector, straight_windows: Sequence[tuple[int, ...]] | None = None,
) -> bytes:
    """Pack nonempty ranks as [rank:4, min(count,7):3, natural straight:1]."""
    if straight_windows is None:
        from .rule import STRAIGHT_WINDOWS

        straight_windows = STRAIGHT_WINDOWS
    totals = rank_counts(counts)
    centers = {window[2] for window in straight_windows if all(totals[r] for r in window)}
    return bytes((rank << 4) | (min(count, 7) << 1) | (rank in centers)
                 for rank, count in enumerate(totals) if count)


def dense_to_patch(hand: HandVector) -> CardPatch:
    return bytes(item for rank, count in enumerate(hand) if count for item in (rank, count))


def patch_entries(patch: CardPatch):
    """Iterate a canonical patch, rejecting invalid or duplicate rank records."""
    if not isinstance(patch, bytes) or len(patch) % 2:
        raise ValueError("Invalid card patch")
    previous = -1
    for rank, count in zip(patch[::2], patch[1::2]):
        if not previous < rank < N_RANKS or not count or (rank >= N_RANKS_NO_JOKERS and count > 3):
            raise ValueError("Invalid card patch record")
        previous = rank
        yield rank, count


def patch_to_dense(patch: CardPatch) -> HandVector:
    hand = bytearray(N_RANKS)
    for rank, count in patch_entries(patch):
        hand[rank] = count
    return bytes(hand)


def subtract(hand: HandVector, patch: CardPatch) -> HandVector:
    updated = bytearray(hand)
    for rank, count in patch_entries(patch):
        held = hand[rank]
        if rank < N_RANKS_NO_JOKERS:
            if any(needed > available for needed, available in zip(SUIT_COUNTS[count], SUIT_COUNTS[held])):
                raise ValueError("Cards are not in hand")
        elif count > held:
            raise ValueError("Jokers are not in hand")
        updated[rank] -= count
    return bytes(updated)


@dataclass(frozen=True, slots=True)
class VectorCombo:
    cards: HandVector
    type: int
    key_rank: int
