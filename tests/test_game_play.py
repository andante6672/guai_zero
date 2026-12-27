from __future__ import annotations

import unittest
from collections import Counter

from guai_zero.game import card_basics
<<<<<<< HEAD
from guai_zero.game.game_play_scratch import deal_cards
=======
from guai_zero.game.game_play import deal_cards
>>>>>>> origin/main


class TestDealCards(unittest.TestCase):
    def assert_deal_integrity(
        self,
        piles: list[list[card_basics.Card]],
        expected_sizes: list[int],
        expected_total: int,
    ) -> None:
        # 1. 每堆数量正确
        actual_sizes = [len(pile) for pile in piles]
        self.assertEqual(actual_sizes, expected_sizes)

        # 2. 总牌数正确
        self.assertEqual(sum(actual_sizes), expected_total)

        # 3. 所有牌恰好被分配一次
        all_cards = [card for pile in piles for card in pile]
        self.assertEqual(len(all_cards), expected_total)

        # 多副牌会有重复 Card，因此使用 Counter 比较
        expected_counter = Counter(
            card_basics.DECK54
            if expected_total % len(card_basics.DECK54) == 0
            else card_basics.DECK52
        )
        # 更稳妥的方式是由调用方传入期望牌堆；这里仅用于本测试的固定场景。
        self.assertEqual(Counter(all_cards), expected_counter)

    def test_doudizhu_one_deck(self):
        piles = deal_cards(
            n_decks=1,
            n_piles=4,
            seed=42,
            pile_sizes=[17, 17, 17, 3],
            joker_included=True,
        )

        self.assertEqual(len(piles), 4)
        self.assertEqual([len(pile) for pile in piles], [17, 17, 17, 3])

        all_cards = [card for pile in piles for card in pile]
        self.assertEqual(len(all_cards), 54)
        self.assertEqual(Counter(all_cards), Counter(card_basics.DECK54))

    def test_guandan_two_decks_four_players(self):
        # 掼蛋：2 副牌，4 人，每人 27 张。
        piles = deal_cards(
            n_decks=2,
            n_piles=4,
            seed=42,
            joker_included=True,
        )

        self.assertEqual(len(piles), 4)
        self.assertEqual([len(pile) for pile in piles], [27, 27, 27, 27])

        all_cards = [card for pile in piles for card in pile]
        self.assertEqual(len(all_cards), 108)
        self.assertEqual(
            Counter(all_cards),
            Counter(card_basics.DECK54 * 2),
        )

    def test_four_player_doudizhu_two_decks(self):
        # 四人斗地主：2 副牌，4 个玩家各 25 张，另留 8 张底牌。
        piles = deal_cards(
            n_decks=2,
            n_piles=5,
            seed=42,
            pile_sizes=[25, 25, 25, 25, 8],
            joker_included=True,
        )

        self.assertEqual(len(piles), 5)
        self.assertEqual([len(pile) for pile in piles], [25, 25, 25, 25, 8])

        all_cards = [card for pile in piles for card in pile]
        self.assertEqual(len(all_cards), 108)
        self.assertEqual(
            Counter(all_cards),
            Counter(card_basics.DECK54 * 2),
        )

    def test_bridge_one_deck_no_jokers(self):
        piles = deal_cards(
            n_decks=1,
            n_piles=4,
            seed=42,
            joker_included=False,
        )

        self.assertEqual(len(piles), 4)
        self.assertEqual([len(pile) for pile in piles], [13, 13, 13, 13])

        all_cards = [card for pile in piles for card in pile]
        self.assertEqual(len(all_cards), 52)
        self.assertEqual(Counter(all_cards), Counter(card_basics.DECK52))

        # 无大小王
        self.assertNotIn(card_basics.Rank.SMALL_JOKER, all_cards)
        self.assertNotIn(card_basics.Rank.BIG_JOKER, all_cards)

    def test_seed_is_reproducible(self):
        first = deal_cards(
            n_decks=1,
            n_piles=4,
            seed=123,
            pile_sizes=[17, 17, 17, 3],
        )
        second = deal_cards(
            n_decks=1,
            n_piles=4,
            seed=123,
            pile_sizes=[17, 17, 17, 3],
        )

        self.assertEqual(first, second)

    def test_different_seeds_can_produce_different_deals(self):
        first = deal_cards(
            n_decks=1,
            n_piles=4,
            seed=1,
            pile_sizes=[17, 17, 17, 3],
        )
        second = deal_cards(
            n_decks=1,
            n_piles=4,
            seed=2,
            pile_sizes=[17, 17, 17, 3],
        )

        # 极小概率会完全相同；如果失败，可以换种子或改为比较排序后的结果。
        self.assertNotEqual(first, second)

    def test_invalid_equal_split_raises(self):
        # 54 张牌不能均分给 4 人。
        with self.assertRaises(ValueError):
            deal_cards(
                n_decks=1,
                n_piles=4,
                seed=0,
                joker_included=True,
            )

    def test_pile_sizes_sum_must_match_deck_length(self):
        # 函数当前没有检查 pile_sizes 总和。
        # 这个测试用于暴露该问题：如果总和不足，末尾牌会被丢弃。
        with self.assertRaises(ValueError):
            deal_cards(
                n_decks=1,
                n_piles=2,
                seed=0,
                pile_sizes=[10, 10],
                joker_included=True,
            )



if __name__ == "__main__":
    unittest.main(verbosity=2)
