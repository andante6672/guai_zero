from collections import Counter
import unittest

from guai_zero.game import Action, ComboType, GameEngine, PASS
from guai_zero.game.card_basics import DECK54
from guai_zero.game.hand_code import decompress_hand

from tests.fixtures import cards, last_card_state


class GameEngineTests(unittest.TestCase):
    def setUp(self):
        self.engine = GameEngine()

    def test_deal_is_seeded_and_preserves_the_three_deck_inventory(self):
        state = self.engine.create_initial_state(seed=21, leader=2)
        self.assertEqual(state, self.engine.create_initial_state(seed=21, leader=2))
        self.assertNotEqual(state.hands, self.engine.create_initial_state(seed=22, leader=2).hands)
        self.assertEqual(state.curr_player, 2)
        self.assertEqual(state.sizes(), (27,) * 6)
        dealt = Counter(card for hand in state.hands for card in decompress_hand(hand))
        self.assertEqual(dealt, Counter(DECK54 * 3))

    def test_play_replaces_only_the_acting_hand(self):
        state = self.engine.from_hands([cards(hand) for hand in ("S3 H4", "H4", "D5", "C6", "S7", "H8")])
        after = self.engine.apply_action(state, Action.from_cards(cards("S3")))
        self.assertEqual(decompress_hand(after.hands[0]), cards("H4"))
        self.assertEqual(decompress_hand(state.hands[0]), cards("S3 H4"))
        for seat in range(1, 6):
            with self.subTest(seat=seat):
                self.assertIs(after.hands[seat], state.hands[seat])

    def test_all_remaining_players_pass_when_last_player_finished(self):
        state = self.engine.from_hands([cards(hand) for hand in ("S3", "H4", "D5", "C6", "S7", "H8")])
        after = self.engine.apply_action(state, Action.from_cards(cards("S3")))
        self.assertEqual(after.finish_order, (0,))
        self.assertEqual(after.active_players[0], -1)
        for seat in range(1, 6):
            self.assertEqual(after.curr_player, seat)
            self.assertIsNotNone(after.last_combo_type)
            previous = after
            after = self.engine.apply_action(after, PASS)
            self.assertIs(after.hands, previous.hands)
        self.assertEqual(after.curr_player, 1)
        self.assertIsNone(after.last_combo_type)

    def test_active_last_player_releads_after_other_active_players_pass(self):
        hands = [cards(hand) for hand in ("S3 S9", "", "D5", "C6", "S7", "H8")]
        state = self.engine.from_hands(hands, finish_order=(1,))
        state = self.engine.apply_action(state, Action.from_cards(cards("S3")))
        for seat in (2, 3, 4, 5):
            self.assertEqual(state.curr_player, seat)
            state = self.engine.apply_action(state, PASS)
        self.assertEqual(state.curr_player, 0)
        self.assertIsNone(state.last_combo_type)

    def test_new_play_resets_the_pass_count(self):
        hands = [cards(hand) for hand in ("S3 S9", "H4", "D5 DJ", "C6", "S7", "H8")]
        state = self.engine.apply_action(self.engine.from_hands(hands), Action.from_cards(cards("S3")))
        state = self.engine.apply_action(state, PASS)
        self.assertEqual(state.n_passes, 1)
        state = self.engine.apply_action(state, Action.from_cards(cards("D5")))
        self.assertEqual(state.n_passes, 0)
        self.assertEqual(state.last_non_pass_player, 2)
        self.assertEqual(state.last_key_rank_level, 2)

    def test_rejects_leading_pass_forged_summary_and_unheld_suit(self):
        hands = [cards(hand) for hand in ("S3 S9", "H4", "D5", "C6", "S7", "H8")]
        state = self.engine.from_hands(hands)
        physical = Action.from_cards(cards("S3")).cards
        invalid = (PASS, Action(ComboType.SINGLE, 9, physical), Action.from_cards(cards("H3")))
        for action in invalid:
            with self.subTest(action=action), self.assertRaises(ValueError):
                self.engine.apply_action(state, action)

    def test_finishing_the_third_teammate_ends_the_game_immediately(self):
        final = self.engine.apply_action(last_card_state(self.engine), Action.from_cards(cards("BJ")))
        self.assertTrue(final.terminal)
        self.assertEqual(final.curr_player, -1)
        self.assertEqual(final.finish_order, (2, 4, 0))
        self.assertEqual(final.scores, (8, 0))
        self.assertEqual((final.winner, final.value(0), final.value(1)), (0, 1.0, -1.0))
        self.assertEqual(self.engine.get_legal_actions(final), [])
        with self.assertRaisesRegex(ValueError, "terminal"):
            self.engine.apply_action(final, PASS)

    def test_endgame_validates_out_seats_and_table_rotation(self):
        hands = [cards(hand) for hand in ("S3", "", "D5", "C6", "S7", "H8")]
        with self.assertRaisesRegex(ValueError, "Finish order"):
            self.engine.from_hands(hands)
        with self.assertRaisesRegex(ValueError, "Responding seat"):
            self.engine.from_hands(hands, leader=3, finish_order=(1,), last_player=0,
                                   last_action=Action.from_cards(cards("H4")))
