from dataclasses import replace
from functools import lru_cache
from itertools import combinations
from random import Random
import unittest

from guai_zero.game import Action, ComboType, GameEngine, GamePlay, Observation, PASS
from guai_zero.game.card_basics import DECK54
from guai_zero.game.combo_generator import get_legal_actions
from guai_zero.game.hand_code import EMPTY_HAND, compress_hand, dense_to_patch, subtract
from guai_zero.game.rule import DEFAULT_RULES
from guai_zero.strategy.heuristic import HandPlanner, choose, decide
from tests.fixtures import cards


def action(names):
    return Action.from_cards(cards(names))


def situation(names, last=None, seat=5, sizes=(0, 18, 18, 18, 18, 18)):
    held = cards(names)
    target = action(last) if last else PASS
    obs = Observation(0, compress_hand(held), (len(held), *sizes[1:]), 0, seat if last else -1,
                      target.combo_type, target.key_rank_level, 0, ())
    return obs, get_legal_actions(obs.hand, obs.last_combo_type, obs.last_key_rank_level)


def exhaustive_count(held):
    # Enumerate physical subsets independently of the planner's catalog and masks.
    @lru_cache(None)
    def visit(rest):
        if not rest:
            return 0
        best = len(rest)
        for size in (5, 3, 2, 1):
            for indices in combinations(range(1, len(rest)), size - 1):
                group = [rest[0], *(rest[i] for i in indices)]
                if DEFAULT_RULES.classify(dense_to_patch(compress_hand(group))):
                    left = tuple(c for i, c in enumerate(rest) if i and i not in indices)
                    best = min(best, 1 + visit(left))
        return best

    return visit(tuple(held))


class HandPlannerTests(unittest.TestCase):
    def assert_partition(self, hand, plan):
        for move in plan:
            self.assertFalse(move.is_pass)
            self.assertEqual(DEFAULT_RULES.classify(move.cards), (move.combo_type, move.key_rank_level))
            hand = subtract(hand, move.cards)
        self.assertEqual(hand, EMPTY_HAND)

    def test_exact_count_matches_exhaustive_subsets(self):
        rng = Random(73)
        for size in range(11):
            for i in range(4):
                held = rng.sample(DECK54 * 3, size)
                with self.subTest(size=size, i=i):
                    hand = compress_hand(held)
                    plan = HandPlanner(hand).plan()
                    self.assert_partition(hand, plan)
                    self.assertEqual(len(plan), exhaustive_count(held))

    def test_real_two_move_routes_and_seven_scattered_cards(self):
        for end in ("BJ", "S2 H2", "S2 SJ", "SJ BJ", "S2 D2 SJ", "BJ SJ BJ", "C8 C9 C10 CJ CQ"):
            with self.subTest(end=end):
                hand = compress_hand(cards("H3 H4 H5 H6 H7 " + end))
                plan = HandPlanner(hand).plan()
                self.assertEqual(len(plan), 2)
                self.assert_partition(hand, plan)
        self.assertEqual(len(HandPlanner(compress_hand(cards("S3 H5 D7 C9 HJ DK CA"))).plan()), 7)

    def test_overlapping_joker_and_duplicate_suit_resources(self):
        for name in ("H3 H4 H5 H6 SJ C8 C9 C10 CJ", "H3 H3 H3 H4 H5 H6 H7 SJ BJ BJ"):
            held = cards(name)
            planner = HandPlanner(compress_hand(held))
            self.assertEqual(len(planner.plan()), exhaustive_count(held))
            for move in planner.moves:
                self.assert_partition(planner.hand, (move, *planner.plan(move)))

    def test_greedy_plans_cover_all_cards_and_switch_to_exact_at_ten(self):
        for seed in (1, 5):
            hand = GameEngine().create_initial_state(seed).hands[0]
            planner = HandPlanner(hand)
            for first in planner.moves[::71]:
                self.assert_partition(hand, (first, *planner.plan(first)))
            self.assertGreater(planner.greedy_plans, 0)
        held = cards("S3 S4 S5 S6 S7 H3 H5 H7 H9 HA CA D4 S6 C8 BJ")
        planner = HandPlanner(compress_hand(held))
        self.assertEqual(len(planner.plan(action("S3 S4 S5 S6 S7"))), exhaustive_count(held[5:]))
        self.assertEqual(planner.greedy_plans, 0)


class HeuristicTests(unittest.TestCase):
    def test_secure_route_and_immediate_finish(self):
        result = decide(*situation("H3 H4 H5 H6 H7 BJ"))
        self.assertEqual(result.action, action("BJ"))
        self.assertEqual(result.reason, "secure_finish")
        self.assertEqual(result.remaining, (action("H3 H4 H5 H6 H7"),))
        self.assertEqual(choose(*situation("S2 BJ", "S3 H3", seat=4)), action("S2 BJ"))

    def test_compares_suits_and_preserves_aces(self):
        result = decide(*situation("H3 H4 H5 H6 H7 C7 S2 D2", "S6"))
        self.assertEqual(result.action, action("C7"))
        self.assertIn(ComboType.STRAIGHT_FLUSH, [m.combo_type for m in result.remaining])
        self.assertEqual(result.alternative, action("H7"))
        self.assertEqual(choose(*situation("H3 H5 H7 H9 HA CA D4 S6 C8")), action("H3 D4 H5 S6 H7"))

    def test_save_joker_unless_opponent_can_lead_out(self):
        obs, moves = situation("S3 H5 D7 C9 HJ DK CA BJ", "S2")
        self.assertEqual(choose(obs, moves), PASS)
        self.assertEqual(choose(replace(obs, sizes=(*obs.sizes[:-1], 1)), moves), action("BJ"))

    def test_teammate_finish_changes_pass_leader_and_choice(self):
        engine = GameEngine()
        for left in (False, True):
            env = GamePlay()
            hands = [cards(name) for name in ("", "S3", "S5", "S6", "C3 S5 H7 SJ", "S8")]
            if not left:
                hands[0] = cards("D7")
            env.cur_state = engine.from_hands(hands, leader=4, last_player=0, last_action=action("S2"),
                                              n_passes=3, finish_order=(0,) if left else ())
            result = decide(env.observe(), env.get_legal_actions())
            self.assertEqual(result.action, action("SJ") if left else PASS)
            env.step(PASS)
            env.step(PASS)
            self.assertEqual(result.pass_leader, env.observe().curr_player)

    def test_hidden_hands_are_irrelevant_and_forced_pass_is_legal(self):
        env = GamePlay()
        state = env.reset(7)
        moves = env.get_legal_actions()
        before = decide(env.observe(), moves)
        env.cur_state = replace(state, hands=(state.hands[0], *reversed(state.hands[1:])))
        self.assertEqual(decide(env.observe(), moves), before)
        with self.assertRaises(ValueError):
            choose(env.observe(1), moves)
        self.assertEqual(choose(*situation("D3 H3", "BJ")), PASS)
