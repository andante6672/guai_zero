from collections import Counter
import unittest

from guai_zero.game import Action, ComboType, PASS

from tests.fixtures import cards


class ActionTests(unittest.TestCase):
    def test_wildcard_keeps_its_physical_identity_in_the_action(self):
        physical = cards("H3 D3 SJ")
        action = Action.from_cards(physical)
        self.assertEqual((action.combo_type, action.key_rank_level), (ComboType.TRIPLE, 0))
        self.assertEqual(action.cards, bytes.fromhex("00 14 0D 01"))
        self.assertEqual(Counter(action.physical_cards()), Counter(physical))
        self.assertFalse(action.is_pass)

    def test_empty_action_is_pass(self):
        action = Action.from_cards([])
        self.assertEqual(action, PASS)
        self.assertTrue(action.is_pass)
        self.assertEqual(action.physical_cards(), [])

    def test_bare_four_of_a_kind_is_invalid(self):
        with self.assertRaisesRegex(ValueError, "legal combination"):
            Action.from_cards(cards("S3 H3 D3 C3"))
