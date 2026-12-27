"""card_basics.py 与 rules.py 的基础测试。

运行方式（在项目根目录）：
    python -m pytest tests/ -v

如果没有安装 pytest，也可以直接运行：
    python tests/test_card_basics.py
"""

from __future__ import annotations

import unittest

from guai_zero.game.card_basics import (
    DECK52,
    DECK54,
    SUITLESS_DECK52,
    SUITLESS_DECK54,
    Card,
    Combo,
    ComboType,
    Hand,
    Rank,
    Suit,
    card_canonical_order_index,
)
<<<<<<< HEAD
from guai_zero.game.rule import SuitlessDGLZRule
=======
from guai_zero.game.rules import SuitlessDGLZRule
>>>>>>> origin/main


class TestCard(unittest.TestCase):
    def test_joker_has_no_suit(self):
        small_joker = Card(Rank.SMALL_JOKER)
        big_joker = Card(Rank.BIG_JOKER)

        self.assertIsNone(small_joker.suit)
        self.assertIsNone(big_joker.suit)
        self.assertEqual(repr(small_joker), "SJ")
        self.assertEqual(repr(big_joker), "BJ")

    def test_normal_card_repr_contains_suit_symbol(self):
        card = Card(Rank.ACE, Suit.SPADE)
        self.assertEqual(repr(card), "♠A")

    def test_canonical_order_rank_then_suit(self):
        # 当前实现中，无花色牌的 suit 维度为 -1，因此同点数时排在有花色牌之前。
        suited = Card(Rank.FIVE, Suit.SPADE)
        suitless = Card(Rank.FIVE)

        self.assertLess(
            card_canonical_order_index(suitless),
            card_canonical_order_index(suited),
        )

        # 不同点数首先比较点数。
        self.assertLess(
            card_canonical_order_index(Card(Rank.FIVE, Suit.HEART)),
            card_canonical_order_index(Card(Rank.SIX, Suit.SPADE)),
        )


class TestDeck(unittest.TestCase):
    def test_deck_sizes(self):
        self.assertEqual(len(DECK52), 52)
        self.assertEqual(len(DECK54), 54)
        self.assertEqual(len(SUITLESS_DECK52), 52)
        self.assertEqual(len(SUITLESS_DECK54), 54)

    def test_deck52_contains_each_rank_suit_once(self):
        self.assertEqual(len(set(DECK52)), 52)

        for rank in Rank:
            if rank in (Rank.SMALL_JOKER, Rank.BIG_JOKER):
                continue
            for suit in Suit:
                self.assertIn(Card(rank, suit), DECK52)

    def test_deck54_contains_jokers(self):
        self.assertIn(Card(Rank.SMALL_JOKER), DECK54)
        self.assertIn(Card(Rank.BIG_JOKER), DECK54)

    def test_suitless_deck_has_four_copies_per_normal_rank(self):
        for rank in Rank:
            if rank in (Rank.SMALL_JOKER, Rank.BIG_JOKER):
                continue
            self.assertEqual(
                SUITLESS_DECK52.count(Card(rank)),
                4,
            )


class TestHand(unittest.TestCase):
    def test_hand_length_iteration_contains(self):
        cards = (
            Card(Rank.THREE, Suit.SPADE),
            Card(Rank.FOUR, Suit.HEART),
        )
        hand = Hand(cards)

        self.assertEqual(len(hand), 2)
        self.assertEqual(tuple(hand), cards)
        self.assertIn(cards[0], hand)
        self.assertNotIn(Card(Rank.FIVE), hand)

    def test_hand_sort_does_not_mutate_original_tuple(self):
        original = (
            Card(Rank.SIX, Suit.SPADE),
            Card(Rank.THREE, Suit.HEART),
            Card(Rank.THREE, Suit.SPADE),
        )

        sorted_hand = Hand(original, sort=True)

        # 原始 tuple 不变。
        self.assertEqual(
            original,
            (
                Card(Rank.SIX, Suit.SPADE),
                Card(Rank.THREE, Suit.HEART),
                Card(Rank.THREE, Suit.SPADE),
            ),
        )

        # 排序后：3♠、3♥、6♠。
        self.assertEqual(
            tuple(sorted_hand),
            (
                Card(Rank.THREE, Suit.SPADE),
                Card(Rank.THREE, Suit.HEART),
                Card(Rank.SIX, Suit.SPADE),
            ),
        )

    def test_hand_is_frozen(self):
        hand = Hand((Card(Rank.THREE),))
        with self.assertRaises(Exception):
            hand.cards = ()  # type: ignore[misc]


class TestSuitlessDGLZRule(unittest.TestCase):
    def setUp(self):
        self.rule = SuitlessDGLZRule()

    def test_team_configuration(self):
        self.assertEqual(self.rule.n_decks, 3)
        self.assertEqual(self.rule.n_players, 6)
        self.assertEqual(self.rule.team1, (0, 2, 4))
        self.assertEqual(self.rule.team2, (1, 3, 5))

        for player in (0, 2, 4):
            self.assertEqual(self.rule.team_of[player], 1)
        for player in (1, 3, 5):
            self.assertEqual(self.rule.team_of[player], 2)

    def test_rank_order_map_uses_canonical_order(self):
        rank_map = self.rule.get_rank_order()

        self.assertEqual(rank_map[Rank.THREE], 0)
        self.assertEqual(rank_map[Rank.ACE], 11)
        self.assertEqual(rank_map[Rank.TWO], 12)
        self.assertEqual(rank_map[Rank.SMALL_JOKER], 13)
        self.assertEqual(rank_map[Rank.BIG_JOKER], 14)

    def test_trump_hierarchy_is_none(self):
        self.assertIsNone(self.rule.get_trump_type_hierarchy())

    def test_non_trump_hierarchy(self):
        hierarchy = self.rule.get_non_trump_type_hierarchy()

        self.assertEqual(hierarchy[ComboType.STRAIGHT], 0)
        self.assertEqual(hierarchy[ComboType.TRIPLE_PAIR], 1)
        self.assertEqual(hierarchy[ComboType.QUAD_ONE], 2)
        self.assertEqual(hierarchy[ComboType.QUINT], 3)


class TestComboCanBeat(unittest.TestCase):
    def setUp(self):
        self.rule = SuitlessDGLZRule()

    def make_combo(self, combo_type: ComboType, key_rank: Rank) -> Combo:
        # 这里只构造最小合法卡片数量，用于测试比较逻辑。
        # 具体牌型合法性应由后续 combo 构造/校验模块负责。
        return Combo(
            ((Card(key_rank),)),
            combo_type,
            key_rank,
        )

    def test_same_type_compares_key_rank(self):
        small = self.make_combo(ComboType.SINGLE, Rank.FIVE)
        large = self.make_combo(ComboType.SINGLE, Rank.SIX)

        self.assertFalse(small.can_beat(large, rules=self.rule))
        self.assertTrue(large.can_beat(small, rules=self.rule))

    def test_same_type_equal_rank_does_not_beat(self):
        first = self.make_combo(ComboType.PAIR, Rank.FIVE)
        second = self.make_combo(ComboType.PAIR, Rank.FIVE)

        self.assertFalse(first.can_beat(second, rules=self.rule))
        self.assertFalse(second.can_beat(first, rules=self.rule))

    def test_different_non_trump_types_use_hierarchy(self):
        straight = self.make_combo(ComboType.STRAIGHT, Rank.SEVEN)
        triple_pair = self.make_combo(ComboType.TRIPLE_PAIR, Rank.SIX)

        # STRAIGHT 层级为 0，TRIPLE_PAIR 层级为 1。
        self.assertFalse(straight.can_beat(triple_pair, rules=self.rule))
        self.assertTrue(triple_pair.can_beat(straight, rules=self.rule))

    def test_different_types_not_in_hierarchy_cannot_beat(self):
        single = self.make_combo(ComboType.SINGLE, Rank.ACE)
        straight = self.make_combo(ComboType.STRAIGHT, Rank.THREE)

        # SINGLE 不在 non_trump hierarchy 中，因此不能跨类型比较。
        self.assertFalse(single.can_beat(straight, rules=self.rule))
        self.assertFalse(straight.can_beat(single, rules=self.rule))

    def test_without_rules_uses_default_rank_order(self):
        small = self.make_combo(ComboType.SINGLE, Rank.FIVE)
        large = self.make_combo(ComboType.SINGLE, Rank.SIX)

        self.assertFalse(small.can_beat(large))
        self.assertTrue(large.can_beat(small))

    def test_without_rules_different_types_do_not_compare(self):
        straight = self.make_combo(ComboType.STRAIGHT, Rank.ACE)
        triple_pair = self.make_combo(ComboType.TRIPLE_PAIR, Rank.THREE)

        self.assertFalse(straight.can_beat(triple_pair))
        self.assertFalse(triple_pair.can_beat(straight))


if __name__ == "__main__":
    unittest.main(verbosity=2)
#（注：内容由AI生成）
