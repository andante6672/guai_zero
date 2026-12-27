import importlib.util
from collections import Counter
from itertools import combinations, product
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from guai_zero.encoder.features import ACTION_DIM, STATE_DIM, action_features, observation_features
from guai_zero.game import Action, Card, ComboType, GameEngine, GamePlay, Observation, PASS, Rank, Suit
from guai_zero.game.card_basics import DECK54, RANK_ORDER_DEFAULT
from guai_zero.game.combo_generator import build_catalog, get_legal_actions
from guai_zero.game.hand_code import compress_hand, decompress_hand, dense_count2sparse, dense_to_patch, subtract
from guai_zero.game.rule import COMBO_SIZE, DEFAULT_RULES, FIVE_TYPES, STRAIGHT_WINDOWS
from guai_zero.mcts import MCTS
from guai_zero.selfplay import play_game
from guai_zero.solve import parse_card, solve_exact
from guai_zero.training_data import load_samples, save_samples


def cards(names):
    return [parse_card(name) for name in names.split()]


def key_of(hand):
    action = Action.from_cards(hand)
    return action.combo_type, action.key_rank_level


def reference_five(hand):
    """Exhaustively substitute the at-most-two jokers used in these short cases."""
    choices = [DECK54[:53] if card.rank == Rank.SMALL_JOKER else
               DECK54 if card.rank == Rank.BIG_JOKER else (card,) for card in hand]
    best = None
    windows = {frozenset(w): i for i, w in enumerate(STRAIGHT_WINDOWS)}
    for effective in product(*choices):
        ranks = [RANK_ORDER_DEFAULT[card.rank] for card in effective]
        groups = sorted(Counter(ranks).items(), key=lambda entry: -entry[1])
        shape = [count for _, count in groups]
        flush = effective[0].suit is not None and len({card.suit for card in effective}) == 1
        straight = windows.get(frozenset(ranks)) if shape == [1] * 5 else None
        if shape == [5]:
            kind, level = ComboType.QUINT, groups[0][0]
        elif flush and straight is not None:
            kind, level = ComboType.STRAIGHT_FLUSH, straight
        elif shape == [4, 1]:
            kind, level = ComboType.QUAD_ONE, groups[0][0]
        elif shape == [3, 2]:
            kind, level = ComboType.TRIPLE_PAIR, groups[0][0]
        elif flush:
            kind, level = ComboType.FLUSH, max(ranks)
        elif straight is not None:
            kind, level = ComboType.STRAIGHT, straight
        else:
            continue
        candidate = FIVE_TYPES.index(kind), -level
        if best is None or candidate > best:
            best = candidate
    return None if best is None else (FIVE_TYPES[best[0]], -best[1])


class RulesAndEncodingTests(unittest.TestCase):
    def test_dense_sparse_and_suit_window_layout(self):
        hand = cards("S3 S3 H3 S4 H4 D4 S5 H5 D5 S6 H6 D6 S7 H7 D7 S8 H8")
        dense = compress_hand(hand)
        self.assertIsInstance(dense, bytes)
        self.assertEqual(len(dense), 15)
        self.assertEqual(Counter(decompress_hand(dense)), Counter(hand))
        self.assertEqual(dense_count2sparse(dense), bytes.fromhex("06 16 27 37 46 54"))
        self.assertEqual(build_catalog(dense).straight_flush_records, bytes.fromhex("02 03 42 43"))
        patch = Action.from_cards(cards("S3")).cards
        self.assertEqual(build_catalog(subtract(dense, patch)).straight_flush_records, bytes.fromhex("02 03 42 43"))
        self.assertEqual(build_catalog(subtract(subtract(dense, patch), patch)).straight_flush_records,
                         bytes.fromhex("03 42 43"))
        self.assertEqual(compress_hand(cards("S7 S7 S7 H7 H7 H7 D7 D7 D7 C7 C7 C7"))[4], 255)
        self.assertEqual(dense_count2sparse(compress_hand(cards("S7 S7 S7 H7 H7 H7 D7"))), bytes([0x4E]))
        with self.assertRaises(ValueError):
            compress_hand(cards("S7 S7 S7 S7"))
        with self.assertRaises(ValueError):
            subtract(compress_hand(cards("C7")), Action.from_cards(cards("S7")).cards)

    def test_project_rank_and_joker_rules(self):
        for n in (1, 2, 3):
            self.assertGreater(key_of(cards("S2 " * n))[1], key_of(cards("HA " * n))[1])
            self.assertGreater(key_of(cards("SJ " * n))[1], key_of(cards("S2 " * n))[1])
            self.assertGreater(key_of(cards("BJ " * n))[1], key_of(cards("SJ " * n))[1])
        self.assertEqual(key_of(cards("BJ BJ SJ")), key_of(cards("SJ SJ SJ")))
        self.assertEqual(key_of(cards("BJ BJ BJ SJ SJ")), (ComboType.QUINT, 13))
        self.assertEqual(key_of(cards("S3 H4 D5 C6 BJ")), (ComboType.STRAIGHT, 1))
        self.assertEqual(key_of(cards("H3 H4 H5 H6 SJ")), (ComboType.STRAIGHT_FLUSH, 1))
        self.assertEqual(key_of(cards("H4 H4 H4 H3 H3")), (ComboType.TRIPLE_PAIR, 1))
        left, right = cards("HA HJ H8 H6 H3"), cards("SA SQ S9 S5 S4")
        self.assertEqual(key_of(left), key_of(right))
        self.assertFalse(DEFAULT_RULES.beats(*key_of(left), *key_of(right)))
        with self.assertRaises(ValueError):
            key_of(cards("SQ HK DA C2 S3"))

    def test_wildcard_classification_matches_independent_search(self):
        rng = Random(11)
        samples = [cards("H3 H4 H5 H6 SJ"), cards("C2 D4 BJ SJ H4"),
                   cards("S3 H4 BJ BJ SJ")[:4] + cards("D5"),
                   cards("H3 H3 H4 SJ BJ"), cards("SA SJ BJ H2 D3")]
        for n_jokers in (0, 1, 2):
            samples.extend(rng.sample(DECK54[:-2], 5 - n_jokers) + list(DECK54[-n_jokers:])
                           if n_jokers else rng.sample(DECK54[:-2], 5) for _ in range(8))
        for hand in samples:
            with self.subTest(hand=hand):
                patch = dense_to_patch(compress_hand(hand))
                self.assertEqual(DEFAULT_RULES.classify(patch), reference_five(hand))

    def test_scaffold_matches_all_physical_subsets(self):
        rng = Random(7)
        deck = list(DECK54) * 3
        hands = [cards("S3 S3 H3 H4 H5 H6 H7 H8 SJ SJ BJ BJ"),
                 cards("H3 H4 H5 H6 H7 S3 D4 C5 SJ BJ BJ BJ")]
        hands.extend(rng.sample(deck, 11) for _ in range(16))
        for hand in hands:
            encoded = compress_hand(hand)
            reference = set()
            for size in (1, 2, 3, 5):
                for subset in combinations(hand, size):
                    patch = dense_to_patch(compress_hand(subset))
                    summary = DEFAULT_RULES.classify(patch)
                    if summary:
                        reference.add(Action(*summary, patch))
            actual = get_legal_actions(encoded)
            self.assertEqual(len(actual), len(set(actual)))
            self.assertEqual(set(actual), reference)
            for combo in COMBO_SIZE:
                expected = {action for action in reference
                            if DEFAULT_RULES.beats(action.combo_type, action.key_rank_level, combo, 3)}
                self.assertEqual(set(get_legal_actions(encoded, combo, 3)), expected | {PASS})

    def test_equal_straights_prefer_preserving_natural_straight_flush(self):
        hand = compress_hand(cards("H6 H7 H8 H9 H10 C4 D5 C6 D7 C8"))
        actions = get_legal_actions(hand)
        keep = Action.from_cards(cards("C4 D5 C6 D7 C8"))
        split = Action.from_cards(cards("C4 D5 H6 H7 H8"))
        self.assertLess(actions.index(keep), actions.index(split))


class EngineTests(unittest.TestCase):
    def setUp(self):
        self.engine = GameEngine()

    def test_deal_seed_and_inventory(self):
        first = self.engine.create_initial_state(seed=21)
        self.assertEqual(first, self.engine.create_initial_state(seed=21))
        self.assertNotEqual(first, self.engine.create_initial_state(seed=22))
        self.assertEqual(first.sizes(), (27,) * 6)
        all_cards = Counter(card for hand in first.hands for card in decompress_hand(hand))
        self.assertEqual(all_cards, Counter(DECK54 * 3))

    def test_pass_threshold_when_last_seat_finishes(self):
        state = self.engine.from_hands([cards(hand) for hand in ("S3", "H4", "D5", "C6", "S7", "H8")])
        after = self.engine.apply_action(state, Action.from_cards(cards("S3")))
        self.assertEqual(after.finish_order, (0,))
        self.assertEqual(after.active_players[0], -1)
        self.assertIs(after.hands[1], state.hands[1])
        for current in range(1, 6):
            self.assertEqual(after.curr_player, current)
            previous = after
            after = self.engine.apply_action(after, PASS)
            self.assertIs(after.hands, previous.hands)
        self.assertEqual(after.curr_player, 1)
        self.assertIsNone(after.last_combo_type)
        self.assertEqual(state.sizes(), (1,) * 6)

    def test_active_leader_releases_table_and_rejects_forgery(self):
        hands = [cards(hand) for hand in ("S3 S9", "", "D5", "C6", "S7", "H8")]
        state = self.engine.from_hands(hands, finish_order=(1,))
        with self.assertRaises(ValueError):
            self.engine.apply_action(state, PASS)
        good = Action.from_cards(cards("S3"))
        with self.assertRaises(ValueError):
            self.engine.apply_action(state, Action(ComboType.SINGLE, 9, good.cards))
        state = self.engine.apply_action(state, good)
        for current in (2, 3, 4, 5):
            self.assertEqual(state.curr_player, current)
            state = self.engine.apply_action(state, PASS)
        self.assertEqual(state.curr_player, 0)
        self.assertIsNone(state.last_combo_type)

    def test_all_terminal_scores_and_exact_search(self):
        orders = ((0, 2, 4), (0, 1, 2, 4), (0, 1, 2, 3, 4), (0, 1, 2, 3, 5), (0, 1, 3, 5))
        for order, score in zip(orders, (8, 5, 3, 1, 0)):
            for flip in (0, 1):
                seats = tuple(seat ^ flip for seat in order)
                hands = [[] if seat in seats else cards("SA") for seat in range(6)]
                state = self.engine.from_hands(hands, finish_order=seats)
                self.assertEqual(state.scores[flip], score)
                self.assertEqual(state.value(flip), score / 8)
                self.assertEqual(self.engine.get_legal_actions(state), [])
                with self.assertRaises(ValueError):
                    self.engine.apply_action(state, PASS)
        state = self.engine.from_hands([cards(hand) for hand in ("BJ", "S4", "", "H8", "", "DA")],
                                       finish_order=(2, 4), last_player=5, last_action=Action.from_cards(cards("SA")))
        exact = solve_exact(self.engine, state)
        self.assertEqual(exact.final_state.scores, (8, 0))
        self.assertEqual(MCTS(self.engine, n_sims=12).best_move(state), exact.line[0][1])

    def test_hidden_selfplay_and_feature_dimensions(self):
        env = GamePlay()
        self.assertEqual(len(env.reset().hands), 6)
        view = env.observe()
        features = observation_features(view)
        self.assertEqual(features.shape, (STATE_DIM,))
        self.assertFalse(features[54:324].any())
        self.assertEqual(action_features(env.get_legal_actions()).shape[1], ACTION_DIM)
        samples = play_game(env, MCTS(env.engine, n_sims=1), reveal=False)
        self.assertTrue(env.cur_state.terminal)
        self.assertTrue(all(isinstance(sample.position, Observation) and
                            np.isclose(sample.policy.sum(), 1) and
                            sample.value == env.cur_state.value(sample.position.player % 2)
                            for sample in samples))
        with TemporaryDirectory() as directory:
            file = Path(directory) / "samples.pkl"
            save_samples(file, samples)
            loaded = load_samples(file)
            self.assertEqual(loaded[0].actions, samples[0].actions)

    def test_search_does_not_flip_value_on_same_team_turn(self):
        hands = [cards(hand) for hand in ("S3 D10", "", "C4 S2", "H9", "H5", "CK")]
        state = self.engine.from_hands(hands, finish_order=(1,))
        action = Action.from_cards(cards("D10"))
        child = self.engine.apply_action(state, action)
        self.assertEqual(child.curr_player, 2)
        self.assertEqual(child.team(), state.team())
        self.assertEqual(solve_exact(self.engine, state).line[0][1], action)
        self.assertEqual(MCTS(self.engine, n_sims=256).best_move(state), action)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch extra is optional")
    def test_training_checkpoint_and_policy_inference(self):
        from guai_zero.network import NetEvaluator, load_checkpoint
        from guai_zero.train import train

        env = GamePlay()
        samples = play_game(env, MCTS(env.engine, n_sims=1))
        with TemporaryDirectory() as directory:
            file = Path(directory) / "model.pt"
            train(samples[:8], file, steps=1, batch_size=4)
            evaluator = NetEvaluator(load_checkpoint(file))
            actions, visits = MCTS(env.engine, evaluator, n_sims=3).run(samples[0].position)
            self.assertEqual(actions, list(samples[0].actions))
            self.assertAlmostEqual(float(visits.sum()), 1)
