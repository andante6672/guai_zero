from dataclasses import replace
import unittest

from guai_zero.game import ComboType, GamePlay, PASS
from guai_zero.game.hand_code import compress_hand
from guai_zero.strategy.heuristic import decide
from guai_zero.strategy.team_play import TeamView, read_history
from tests.fixtures import cards
from tests.strategy.test_heuristic import action, situation


class PublicHistoryTests(unittest.TestCase):
    def test_joker_substitution_deducts_physical_faces_only(self):
        env = GamePlay()
        env.reset(3)
        opening = next(a for a in env.get_legal_actions()
                       if a.combo_type == ComboType.PAIR and any(c.suit is None for c in a.physical_cards()))
        env.step(opening)
        env.step(PASS)
        obs = env.observe()
        reads, outside = read_history(obs)
        self.assertEqual(reads[0].played, compress_hand(opening.physical_cards()))
        self.assertEqual(reads[0].lead, 2)
        self.assertEqual(reads[1].passes, 1)
        self.assertEqual(outside, bytes(map(sum, zip(*(hand for i, hand in enumerate(env.cur_state.hands)
                                                    if i != obs.player)))))
        self.assertIsNone(read_history(replace(obs, history=obs.history[1:]))[1])

    def test_complete_inventory_can_prove_highest_pair_but_partial_cannot(self):
        env = GamePlay()
        env.reset(13)
        self.assertGreaterEqual(env.observe().hand[-1], 2)
        obs = env.observe()
        self.assertTrue(TeamView(obs).unbeatable(ComboType.PAIR, 13))
        partial = replace(obs, sizes=(27, 24, 27, 27, 27, 27))
        self.assertFalse(TeamView(partial).unbeatable(ComboType.PAIR, 13))

    def test_empty_trick_resets_lead_and_no_other_hand_is_observed(self):
        env = GamePlay()
        env.reset(0)
        env.step(action_for_size(env, 1))
        for _ in range(5):
            env.step(PASS)
        env.step(action_for_size(env, 5))
        obs = env.observe()
        reads, _ = read_history(obs)
        self.assertEqual(reads[0].lead, 5)
        actions = env.get_legal_actions()
        decision = decide(obs, actions, team_play=True)
        hands = list(env.cur_state.hands)
        hands[2], hands[5] = hands[5], hands[2]
        env.cur_state = replace(env.cur_state, hands=tuple(hands))
        self.assertEqual(decide(env.observe(), actions, team_play=True), decision)


def action_for_size(env, size):
    return next(m for m in env.get_legal_actions() if len(m.physical_cards()) == size)


class TeamPlayTests(unittest.TestCase):
    def test_intervening_opponent_changes_offer_to_teammate(self):
        obs, moves = situation("S3 H3 S2 D2 H4 H5 H6 H7 H8 S9 HK", sizes=(0, 1, 2, 16, 17, 14))
        obs = replace(obs, history=((2, action("S2 D2")),))
        offer = decide(obs, moves, team_play=True)
        self.assertEqual(offer.action, action("S3 H3"))
        self.assertEqual(offer.reason, "assist")
        contested = replace(obs, sizes=(11, 2, 2, 16, 17, 14))
        self.assertNotEqual(decide(contested, moves, team_play=True).action.combo_type, ComboType.PAIR)
        self.assertEqual(decide(contested, moves), decide(obs, moves))

    def test_protects_team_lead_unless_next_opponent_can_finish(self):
        obs, moves = situation("S3 H5 D7 C9 HJ DK CA BJ", "S2", seat=4)
        self.assertEqual(decide(obs, moves, team_play=True).action, PASS)
        danger = replace(obs, sizes=(8, 1, 18, 18, 18, 18), n_passes=1)
        self.assertEqual(decide(danger, moves, team_play=True).action, action("BJ"))
        self.assertEqual(decide(danger, moves).action, PASS)

    def test_interception_precedes_saving_the_joker_when_racing_for_head(self):
        obs, moves = situation("S3 H5 D7 C9 HJ DK CA BJ", "S2", sizes=(0, 18, 18, 18, 18, 6))
        obs = replace(obs, history=((5, action("S2")),))
        self.assertEqual(decide(obs, moves, team_play=True).reason, "intercept")
        self.assertEqual(decide(obs, moves, team_play=True).action, action("BJ"))
        later = replace(obs, finish_order=(3,), sizes=(8, 18, 18, 0, 18, 6))
        self.assertEqual(decide(later, moves, team_play=True).action, PASS)
