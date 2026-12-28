from itertools import combinations
from random import Random
import unittest

from guai_zero.game import Action, ComboType, PASS
from guai_zero.game.card_basics import DECK54
from guai_zero.game.combo_generator import build_catalog, get_legal_actions
from guai_zero.game.hand_code import compress_hand, dense_to_patch, subtract
from guai_zero.game.rule import COMBO_SIZE, DEFAULT_RULES

from tests.fixtures import cards


def exhaustive_actions(hand):
    result = set()
    for size in (1, 2, 3, 5):
        for subset in combinations(hand, size):
            patch = dense_to_patch(compress_hand(subset))
            summary = DEFAULT_RULES.classify(patch)
            if summary is not None:
                result.add(Action(*summary, patch))
    return result


class ComboGeneratorTests(unittest.TestCase):
    def test_catalog_records_suit_and_window(self):
        hand = compress_hand(cards("S3 S3 H3 S4 H4 D4 S5 H5 D5 S6 H6 D6 S7 H7 D7 S8 H8"))
        catalog = build_catalog(hand)
        self.assertEqual(catalog.rank_units, bytes.fromhex("06 16 27 37 46 54"))
        self.assertEqual(catalog.straight_flush_records, bytes.fromhex("02 03 42 43"))

    def test_catalog_retains_window_until_last_copy_is_played(self):
        hand = compress_hand(cards("S3 S3 S4 S5 S6 S7 S8"))
        patch = Action.from_cards(cards("S3")).cards
        self.assertEqual(build_catalog(subtract(hand, patch)).straight_flush_records, bytes.fromhex("02 03"))
        self.assertEqual(build_catalog(subtract(subtract(hand, patch), patch)).straight_flush_records, b"\x03")

    def test_catalog_rescans_windows_when_a_joker_is_spent(self):
        hand = compress_hand(cards("H3 H4 H5 H6 SJ"))
        patch = Action.from_cards(cards("SJ")).cards
        self.assertEqual(build_catalog(hand).straight_flush_records, bytes.fromhex("41 42"))
        self.assertEqual(build_catalog(subtract(hand, patch)).straight_flush_records, b"")

    def test_leads_and_follows_match_all_physical_subsets(self):
        rng = Random(7)
        deck = list(DECK54) * 3
        hands = [cards("S3 S3 H3 H4 H5 H6 H7 H8 SJ SJ BJ BJ"),
                 cards("H3 H4 H5 H6 H7 S3 D4 C5 SJ BJ BJ BJ")]
        hands.extend(rng.sample(deck, 11) for _ in range(16))
        for hand in hands:
            with self.subTest(hand=hand):
                encoded = compress_hand(hand)
                reference = exhaustive_actions(hand)
                actual = get_legal_actions(encoded)
                self.assertCountEqual(actual, reference)
                for combo in COMBO_SIZE:
                    expected = {action for action in reference
                                if DEFAULT_RULES.beats(action.combo_type, action.key_rank_level, combo, 3)}
                    self.assertCountEqual(get_legal_actions(encoded, combo, 3), expected | {PASS})

    def test_weaker_wildcard_window_cannot_be_declared_stronger_to_follow(self):
        hand = compress_hand(cards("H3 H4 H5 H6 SJ"))
        self.assertEqual(get_legal_actions(hand, ComboType.STRAIGHT_FLUSH, 1), [PASS])

    def test_equal_straights_prefer_preserving_natural_straight_flush(self):
        hand = compress_hand(cards("H6 H7 H8 H9 H10 C4 D5 C6 D7 C8"))
        actions = get_legal_actions(hand)
        keep = Action.from_cards(cards("C4 D5 C6 D7 C8"))
        split = Action.from_cards(cards("C4 D5 H6 H7 H8"))
        self.assertLess(actions.index(keep), actions.index(split))
