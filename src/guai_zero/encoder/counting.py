from typing import Sequence

import numpy as np

from guai_zero.game.card_basics import Card
from guai_zero.game.rule import BaseRuleSet


class CountingEncoder:
    """Rank-only encoder retained for rank experiments."""

    def __init__(self, rules: BaseRuleSet):
        self.rules = rules
        self.rank_to_index = rules.get_rank_order()
        self.index_to_rank = {index: rank for rank, index in self.rank_to_index.items()}

    def encode(self, cards: Sequence[Card]) -> np.ndarray:
        counts = np.zeros(len(self.rank_to_index), dtype=np.int8)
        for card in cards:
            counts[self.rank_to_index[card.rank]] += 1
        return counts

    def decode(self, counts: np.ndarray) -> list[Card]:
        return [Card(self.index_to_rank[index]) for index, count in enumerate(counts)
                for _ in range(count)]
