from __future__ import annotations
from dataclasses import dataclass
from enum import Enum, auto
from typing import Self

import numpy as np


N_RANKS = 15


class ComboType(Enum):
    SINGLE = auto()
    PAIR = auto()
    TRIPLE = auto()
    STRAIGHT = auto()
    CONSECUTIVE_PAIRS = auto()
    PLANE = auto()
    TRIPLE_PAIR = auto()
    BOMB = auto()
    ROCKET = auto()


@dataclass(frozen=True, slots=True)
class Hand:
    """A collection of cards, represented by rank counts."""

    card_count_arr: bytes

    def __post_init__(self):
        if len(self.card_count_arr) != N_RANKS:
            raise ValueError(
                f"Expected {N_RANKS} ranks, got {len(self.card_count_arr)}"
            )

    @property
    def card_ls(self) -> list[int]:
        """Expand rank counts into individual cards."""
        return [
            rank
            for rank, count in enumerate(self.card_count_arr)
            for _ in range(count)
        ]

    @property
    def n_cards(self) -> int:
        return sum(self.card_count_arr)

    def contains(self, other: Hand) -> bool:
        """Whether this hand contains all cards in another hand."""
        return all(
            a >= b
            for a, b in zip(self.card_count_arr, other.card_count_arr)
        )

    def remove(self, other: Hand) -> Self:
        """Return a new hand after removing the specified cards."""
        if not self.contains(other):
            raise ValueError("Hand does not contain the specified cards")

        counts = bytes(
            a - b
            for a, b in zip(self.card_count_arr, other.card_count_arr)
        )
        return type(self)(counts)


@dataclass(frozen=True, slots=True)
class Combo(Hand):
    """A legal card combination with known type and key."""

    type: ComboType
    key: int
