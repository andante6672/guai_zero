from importlib.util import find_spec
import unittest

from guai_zero.game import GamePlay, Observation, PASS
from tests.fixtures import cards


@unittest.skipUnless(find_spec("torch"), "PyTorch extra is optional")
class FirstChoiceTests(unittest.TestCase):
    def test_singleton_fork_uses_public_sizes_and_counts_a_pair_only_once(self):
        from benchmarks.diagnostics.singleton_forks import describe
        from guai_zero.game import Action

        env = GamePlay()
        env.cur_state = env.engine.from_hands(
            [cards(s) for s in ("S4 H4", "D3 C3 S5", "H6", "H5 C5", "S7 D8", "C6")], leader=1)
        obs = env.observe()
        row = describe(obs, Action.from_cards(cards("D3")).cards, PASS.cards)
        self.assertEqual((row["own"], row["teammate"], row["opponent"]), (3, 1, 1))
        self.assertTrue(row["old_split"])
        self.assertFalse(row["new_split"])
        self.assertEqual(row["change"], "play_to_pass")
        row = describe(obs, PASS.cards, Action.from_cards(cards("D3 C3")).cards)
        self.assertEqual(row["change"], "pass_to_play")
        self.assertFalse(row["new_split"])

    def test_first_only_and_whole_policy_differences_are_separate(self):
        from benchmarks.diagnostics.singleton_forks import summarize

        row = dict(deal=1, context="opponent", change="play_to_play", old_split=True, new_split=False,
                   opponent=10, teammate=11, outcomes={k: dict(margin=x) for k, x in
                                                       (("aa", 1), ("ba", -1), ("bb", 3))})
        same = dict(deal=1, context="same", outcomes={k: dict(margin=1) for k in ("aa", "ba", "bb")})
        report = summarize([row, same])
        self.assertEqual(report["all"]["first"], [-1.] * 3)
        self.assertEqual(report["all"]["whole"], [1.] * 3)
        self.assertEqual(report["opponent/True"]["first"], [-2.] * 3)
        self.assertEqual(report["teammate/True"]["n"], 0)

    def test_branches_change_only_first_action_and_preserve_shared_history(self):
        from benchmarks.diagnostics.first_choice import first_choice, outcome
        from benchmarks.arena.teacher_arena import rule_choice

        def old(obs, moves):
            self.assertIsInstance(obs, Observation)
            return moves[0]

        def new(obs, moves):
            self.assertIsInstance(obs, Observation)
            return moves[-1]

        env = GamePlay()
        state = env.reset(21)
        row = first_choice(env, old, new, 0)
        self.assertEqual(row["context"], "lead")
        self.assertTrue(row["before_head"])
        self.assertIs(env.cur_state, state)
        self.assertEqual(env.history, [])
        self.assertNotEqual(row["old"], row["new"])
        for key, expected in row["outcomes"].items():
            def play(obs, moves):
                if len(moves) == 1:
                    return moves[0]
                if obs.player % 2:
                    return rule_choice(obs, moves)
                policy = key[1] if obs.history else key[0]
                return (old if policy == "a" else new)(obs, moves)
            game = GamePlay()
            game.run_episode(play, 21)
            self.assertEqual(outcome(game.cur_state, 0), expected)

    def test_identical_policies_and_zero_margin_head(self):
        from benchmarks.diagnostics.first_choice import difference, first_choice
        from benchmarks.arena.teacher_arena import rule_choice

        env = GamePlay()
        env.cur_state = env.engine.from_hands([cards(s) for s in ("S3", "H4", "D5", "C6", "S7", "H8")])
        row = first_choice(env, rule_choice, rule_choice, 0)
        self.assertEqual(row["context"], "same")
        self.assertEqual(row["outcomes"]["aa"], row["outcomes"]["bb"])
        tied = dict(side=1, outcomes={"aa": dict(head=4, margin=0), "ba": dict(head=3, margin=0)})
        self.assertEqual(difference(tied, "aa", "ba"), (1, 0))

    def test_requires_complete_pairs_without_duplicates(self):
        from benchmarks.diagnostics.first_choice import pairs

        rows = [dict(seed=1, deal=21, side=side, step=step, head=1, margin=0)
                for step in (12, 28) for side in (0, 1)]
        self.assertEqual(len(pairs(rows, [1])), 2)
        for bad in (rows[:-1], rows[::2], rows + rows[:1]):
            with self.assertRaises(ValueError):
                pairs(bad, [1])


@unittest.skipUnless(find_spec("torch"), "PyTorch extra is optional")
class ResponseProbeTests(unittest.TestCase):
    def test_readout_crosses_only_selected_context_in_both_phases(self):
        from dataclasses import replace
        from benchmarks.diagnostics.response_probe import select

        env = GamePlay()
        env.reset(17, 0)
        moves = [env.get_legal_actions()[0], PASS]
        for last, target in ((-1, "lead"), (1, "opponent"), (2, "teammate")):
            for order in ((), (3,)):
                obs = replace(env.observe(), last_non_pass_player=last, finish_order=order)
                for focus in ("lead", "opponent", "teammate"):
                    move = select(obs, moves, 0, lambda o, m: m[0], lambda o, m: m[1], focus=focus)
                    self.assertEqual(move, moves[0] if focus == target else moves[1])

    def test_only_switch_before_head_when_responding_to_an_opponent(self):
        from dataclasses import replace
        from benchmarks.diagnostics.response_probe import select
        from benchmarks.arena.teacher_arena import rule_choice

        env = GamePlay()
        env.reset(11)
        lead = env.observe()
        moves = [env.get_legal_actions()[0], PASS]
        def response(obs, actions):
            return actions[0]
        def rest(obs, actions):
            return actions[-1]
        for last in (1, 3, 5, 2, 4, -1):
            obs = replace(lead, last_non_pass_player=last)
            self.assertEqual(select(obs, moves, 0, response, rest),
                             moves[0] if last in (1, 3, 5) else PASS)
            self.assertEqual(select(replace(obs, finish_order=(3,)), moves, 0, response, rest), PASS)
            self.assertEqual(select(obs, moves, 1, response, rest), rule_choice(obs, moves))

    def test_crossed_contributions_sum_to_whole_per_deal(self):
        from benchmarks.diagnostics.response_probe import summarize

        records = []
        for deal in (4, 5):
            records.append([dict(seed=1, side=side, deal=deal,
                                 outcomes={k: dict(head=0, margin=sign*v) for k, v in
                                           zip(("aa", "ba", "ab", "bb"), (0, 1, 3, 8))})
                            for side, sign in ((0, 1), (1, -1))])
        scores = summarize(records, [1])
        self.assertEqual(scores["response"]["margin"], [0., 0., 0.])
        scores = summarize([[batch[0]] for batch in records], [1])
        self.assertEqual(scores["response"]["margin"][0], 3.)
        self.assertEqual(scores["rest"]["margin"][0], 5.)
        self.assertEqual(scores["whole"]["margin"][0], 8.)
