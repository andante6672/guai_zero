from concurrent.futures import Future
import unittest
from unittest.mock import Mock

import numpy as np

from guai_zero.game import GameEngine
from guai_zero.mcts import MCTS, uniform_evaluator
from guai_zero.mcts.parallel_rollout import ParallelRolloutEvaluator, parallel_rollout

from tests.fixtures import cards, last_card_state


class ParallelRolloutTests(unittest.TestCase):
    def test_all_samples_are_partitioned_and_blend_keeps_network_priors(self):
        engine = GameEngine()
        state = last_card_state(engine)
        actions = engine.get_legal_actions(state)
        priors = np.array([0.75, 0.25])
        pool = Mock()

        def submit(worker, position, seeds):
            self.assertIs(position, state)
            future = Future()
            future.set_result(-0.5 * len(seeds))
            return future

        def network(position, actions):
            self.assertEqual(pool.submit.call_count, 2)
            return priors, 0.5

        pool.submit.side_effect = submit
        evaluator = ParallelRolloutEvaluator(pool, network, workers=2, samples=5, weight=0.25, seed=7)
        actual, value = evaluator(state, actions)
        self.assertIs(actual, priors)
        self.assertEqual(value, 0.25)
        batches = [call.args[-1] for call in pool.submit.call_args_list]
        self.assertEqual(list(map(len, batches)), [3, 2])
        self.assertEqual(len(set(batches[0] + batches[1])), 5)

    def test_tree_root_and_terminal_children_do_not_use_the_rollout_pool(self):
        engine = GameEngine()
        hands = [cards(hand) for hand in ("BJ", "S4", "", "H8", "", "DA")]
        state = engine.from_hands(hands, finish_order=(2, 4))
        pool = Mock()
        evaluator = ParallelRolloutEvaluator(pool, uniform_evaluator, workers=2, samples=2, weight=1, seed=7)
        self.assertEqual(MCTS(engine, evaluator, n_sims=2).best_move(state), engine.get_legal_actions(state)[0])
        pool.submit.assert_not_called()

    def test_spawn_workers_evaluate_a_compact_leaf(self):
        engine = GameEngine()
        hands = [cards(hand) for hand in ("BJ", "S4", "", "H8", "", "DA")]
        state = engine.from_hands(hands, finish_order=(2, 4))
        actions = engine.get_legal_actions(state)

        def network(*args):
            return np.array([1.0]), 0.5

        with parallel_rollout(engine, None, network, workers=2, samples=3, weight=0.5, seed=7) as evaluator:
            priors, value = evaluator(state, actions)
        np.testing.assert_array_equal(priors, [1.0])
        self.assertEqual(value, 0.75)
