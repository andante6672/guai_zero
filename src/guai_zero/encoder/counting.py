from guai_zero.game import card_basics
from guai_zero.game import rules
from typing import Sequence

import numpy as np

class CountingEncoder:
    """将手牌转换为计数向量的编码器。"""

    def __init__(self, rules: rules.BaseRuleSet):
        self.rules = rules
        self.rank_to_index = rules.get_rank_order_map()
        self.index_to_rank = {idx: rank for rank, idx in self.rank_to_index.items()}

    def encode(self, cards: Sequence[card_basics.Card]) -> np.ndarray:
        """将手牌转换为计数向量。"""
        counts = np.zeros(len(self.rank_to_index), dtype=np.int8)
        for card in cards:
            counts[self.rank_to_index[card.rank]] += 1
        return counts

    def decode(self, counts: np.ndarray) -> list[card_basics.Card]:
        """将计数向量转换回手牌。"""
        cards = []
        for idx, count in enumerate(counts):
            rank = self.index_to_rank[idx]
            cards.extend([card_basics.Card(rank)] * count)
        return cards
# def cards_to_counting(cards: Sequence[card_basics.Card]) -> np.ndarray:
#     counts = np.zeros(card_basics.N_RANKS, dtype=np.int8)

#     for card in cards:
#         counts[RANK_INDEX[card.rank]] += 1

#     return counts

if __name__ == "__main__":
    # 测试 CountingEncoder
    rules_instance = rules.SuitlessDGLZRule()
    encoder = CountingEncoder(rules_instance)

    # 创建一些测试卡牌
    test_cards = [
        card_basics.Card(card_basics.Rank.THREE),
        card_basics.Card(card_basics.Rank.THREE),
        card_basics.Card(card_basics.Rank.FIVE),
    ]

    # 编码
    counts = encoder.encode(test_cards)
    print("Encoded counts:", counts)

    # 解码
    decoded_cards = encoder.decode(counts)
    print("Decoded cards:", decoded_cards)