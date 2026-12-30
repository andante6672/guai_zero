from collections import Counter
from itertools import product
from random import Random
import unittest

from guai_zero.game import ComboType, Rank
from guai_zero.game.card_basics import DECK54
from guai_zero.game.hand_code import compress_hand, dense_to_patch
from guai_zero.game.rule import DEFAULT_RULES

from tests.fixtures import cards

FIVE_TYPES = (
    ComboType.STRAIGHT, ComboType.FLUSH, ComboType.TRIPLE_PAIR, ComboType.QUAD_ONE,
    ComboType.STRAIGHT_FLUSH, ComboType.QUINT,
)
RANK_LEVELS = {Rank(name): index for index, name in enumerate("3 4 5 6 7 8 9 10 J Q K A 2 SJ BJ".split())}
NATURAL_RANKS = tuple(map(Rank, "A 2 3 4 5 6 7 8 9 10 J Q K A".split()))
WINDOWS = {frozenset(NATURAL_RANKS[i:i + 5]): i for i in range(10)}


def classify(hand):
    return DEFAULT_RULES.classify(dense_to_patch(compress_hand(hand)))


def reference_five(hand):
    """Exhaustively substitute the at-most-two jokers used in these cases."""
    choices = [DECK54[:53] if card.rank == Rank.SMALL_JOKER else
               DECK54 if card.rank == Rank.BIG_JOKER else (card,) for card in hand]
    best = None
    for effective in product(*choices):
        ranks = [card.rank for card in effective]
        groups = Counter(ranks).most_common()
        shape = [count for _, count in groups]
        flush = effective[0].suit is not None and len({card.suit for card in effective}) == 1
        straight = WINDOWS.get(frozenset(ranks)) if shape == [1] * 5 else None
        if shape == [5]:
            kind, level = ComboType.QUINT, RANK_LEVELS[groups[0][0]]
        elif flush and straight is not None:
            kind, level = ComboType.STRAIGHT_FLUSH, straight
        elif shape == [4, 1]:
            kind, level = ComboType.QUAD_ONE, RANK_LEVELS[groups[0][0]]
        elif shape == [3, 2]:
            kind, level = ComboType.TRIPLE_PAIR, RANK_LEVELS[groups[0][0]]
        elif flush:
            kind, level = ComboType.FLUSH, max(map(RANK_LEVELS.__getitem__, ranks))
        elif straight is not None:
            kind, level = ComboType.STRAIGHT, straight
        else:
            continue
        candidate = FIVE_TYPES.index(kind), -level
        if best is None or candidate > best:
            best = candidate
    return None if best is None else (FIVE_TYPES[best[0]], -best[1])


class RuleTests(unittest.TestCase):
    def test_fixed_rank_order_for_one_two_and_three_cards(self):
        for size in (1, 2, 3):
            with self.subTest(size=size):
                levels = [classify(cards((face + " ") * size))[1] for face in ("HA", "S2", "SJ", "BJ")]
                self.assertEqual(levels, [11, 12, 13, 14])

    def test_all_jokers_take_the_lowest_physical_joker_rank(self):
        cases = (("BJ SJ", "SJ SJ"), ("BJ BJ SJ", "SJ SJ SJ"))
        for physical, equivalent in cases:
            with self.subTest(physical=physical):
                self.assertEqual(classify(cards(physical)), classify(cards(equivalent)))
        self.assertEqual(classify(cards("BJ BJ BJ")), (ComboType.TRIPLE, 14))
        self.assertEqual(classify(cards("BJ BJ BJ SJ SJ")), (ComboType.QUINT, 13))

    def test_five_card_wildcards_choose_best_type_then_weakest_level(self):
        cases = (
            ("S3 H4 D5 C6 BJ", ComboType.STRAIGHT, 1),
            ("H3 H4 H5 H6 SJ", ComboType.STRAIGHT_FLUSH, 1),
            ("S3 S3 H3 D4 BJ", ComboType.QUAD_ONE, 0),
            ("H4 H4 H4 H3 H3", ComboType.TRIPLE_PAIR, 1),
        )
        for physical, combo, level in cases:
            with self.subTest(physical=physical):
                self.assertEqual(classify(cards(physical)), (combo, level))

    def test_straight_endpoints_and_invalid_ace_wrap(self):
        self.assertEqual(classify(cards("SA H2 D3 C4 S5")), (ComboType.STRAIGHT, 0))
        self.assertEqual(classify(cards("S10 HJ DQ CK SA")), (ComboType.STRAIGHT, 9))
        self.assertIsNone(classify(cards("SQ HK DA C2 S3")))

    def test_flush_tie_ignores_suit_and_other_ranks(self):
        left = classify(cards("HA HJ H8 H6 H3"))
        right = classify(cards("SA SQ S9 S5 S4"))
        self.assertEqual(left, (ComboType.FLUSH, 11))
        self.assertEqual(left, right)
        self.assertFalse(DEFAULT_RULES.beats(*left, *right))

    def test_higher_five_card_type_beats_by_type_but_not_cross_length(self):
        for lower, higher in zip(FIVE_TYPES, FIVE_TYPES[1:]):
            with self.subTest(lower=lower, higher=higher):
                self.assertTrue(DEFAULT_RULES.beats(higher, 0, lower, 14))
                self.assertFalse(DEFAULT_RULES.beats(lower, 14, higher, 0))
        self.assertFalse(DEFAULT_RULES.beats(ComboType.QUINT, 14, ComboType.TRIPLE, 0))

    def test_wildcard_classification_matches_independent_search(self):
        rng = Random(11)
        hands = [cards(names) for names in (
            "H3 H4 H5 H6 SJ", "C2 D4 BJ SJ H4", "S3 H4 BJ BJ D5",
            "H3 H3 H4 SJ BJ", "SA SJ BJ H2 D3",
        )]
        for joker_count in (0, 1, 2):
            hands.extend(rng.sample(DECK54[:-2], 5 - joker_count) + list(DECK54[54 - joker_count:])
                         for _ in range(8))
        for hand in hands:
            with self.subTest(hand=hand):
                self.assertEqual(classify(hand), reference_five(hand))

    def test_scoring_uses_head_team_and_remaining_seats(self):
        cases = (((1, 3, 5), 8), ((3, 5), 5), ((5,), 3), ((4,), 1), ((2, 4), 0))
        for remaining, points in cases:
            for head in (0, 1):
                active = tuple(seat if (seat ^ head) in remaining else -1 for seat in range(6))
                with self.subTest(head=head, remaining=remaining):
                    expected = (points, 0) if head == 0 else (0, points)
                    self.assertEqual(DEFAULT_RULES.score(head, active), expected)
        self.assertIsNone(DEFAULT_RULES.score(0, (-1, 1, 2, 3, 4, 5)))
