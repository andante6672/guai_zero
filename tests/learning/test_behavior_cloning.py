from dataclasses import replace
from importlib.util import find_spec
import json
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from guai_zero.game import GamePlay
from guai_zero.training_data import Sample
from tests.fixtures import last_card_state


@unittest.skipUnless(find_spec("torch"), "PyTorch extra is optional")
class BehaviorCloningTests(unittest.TestCase):
    def setUp(self):
        env = GamePlay()
        env.cur_state = last_card_state(env.engine)
        self.state = env.cur_state
        self.row = Sample(env.observe(), tuple(env.get_legal_actions()), np.array([1., 0.]), 1.)

    def test_split_rejects_repeated_deals(self):
        from guai_zero.learning.behavior_cloning import read_splits

        with TemporaryDirectory() as name:
            path = Path(name)
            (path / "deals.json").write_text(json.dumps(dict(train=[dict(deal=4)], validation=[dict(deal=4)])))
            with self.assertRaises(ValueError):
                read_splits(path)

    def test_rejects_hidden_information_leaks_and_bad_labels(self):
        from guai_zero.learning.behavior_cloning import batches

        for bad in (replace(self.row, position=self.state),
                    replace(self.row, position=replace(self.row.position, player=1)),
                    replace(self.row, policy=np.array([.5, .5])),
                    replace(self.row, actions=())):
            with self.assertRaises(ValueError):
                list(batches([bad]))

    def test_policy_training_ignores_return_and_keeps_value_head_fixed(self):
        from copy import deepcopy
        import torch
        from guai_zero.learning.behavior_cloning import batches, train_epoch, validate
        from guai_zero.network import PolicyValueNet

        torch.manual_seed(5)
        model = PolicyValueNet(8, reveal=False)
        model.enable_context_weights()
        original = deepcopy(model)
        other = deepcopy(model)
        data = list(batches([self.row]))
        before = validate(model, data)
        self.assertEqual(before["finish"], 1)
        self.assertEqual(before["missed"], 1 - before["accuracy"])
        for net, reward in ((model, 1.), (other, -1.)):
            opt = torch.optim.AdamW(net.parameters(), lr=0.01)
            train_epoch(net, opt, list(batches([replace(self.row, value=reward)])), Random(3))
        self.assertLess(validate(model, data)["loss"], before["loss"])
        self.assertEqual(before["by_context"]["opponent"]["count"], 1)
        for k, v in model.state_dict().items():
            torch.testing.assert_close(v, other.state_dict()[k])
            if k.startswith("value_head."):
                torch.testing.assert_close(v, original.state_dict()[k])

    def test_pass_head_validation_chooses_category_before_physical_card(self):
        import torch
        from guai_zero.learning.behavior_cloning import batches, validate
        from guai_zero.game import Action, PASS
        from guai_zero.network import PolicyValueNet
        from tests.fixtures import cards

        model = PolicyValueNet(8, reveal=False)
        model.enable_pass_head()
        with torch.no_grad():
            for p in model.parameters():
                p.zero_()
            model.pass_head.bias.fill_(torch.logit(torch.tensor(.4)))
        env = GamePlay()
        env.cur_state = env.engine.from_hands(
            [cards(s) for s in ("H7 C7", "S4", "", "H8", "", "DA")],
            finish_order=(2, 4), last_player=5, last_action=Action.from_cards(cards("S6")))
        moves = (Action.from_cards(cards("H7")), PASS, Action.from_cards(cards("C7")))
        row = Sample(env.observe(), moves, np.array([1., 0., 0.]), 1.)
        data = list(batches([row]))
        s, a, _, mask, _ = data[0]
        self.assertEqual(model(s, a, mask)[0].argmax(1).item(), 1)
        self.assertEqual(validate(model, data)["accuracy"], 1.)

    def test_arena_matches_initial_and_continued_training_separately(self):
        from benchmarks.arena.cloning_arena import matched_training

        base = dict(train=[3], validation=[4], data="deals", epochs=8, lr=1e-3, runs={"901": []})
        variant = dict(base, remaining_hand=True)
        self.assertTrue(matched_training(variant, base))
        for change in (dict(data="other"), dict(epochs=7), dict(runs={"907": []}), dict(validation=[5])):
            self.assertFalse(matched_training(variant, {**base, **change}))
        continued = dict(base, parent="initial", added={"901": 2})
        self.assertTrue(matched_training(continued, continued))
        self.assertFalse(matched_training(variant, continued))
        self.assertFalse(matched_training(continued, dict(continued, added={"901": 3})))

    def test_arena_pairs_by_deal_and_averages_reference_seeds(self):
        from benchmarks.arena.cloning_arena import summarize

        def pair(x, y):
            return [dict(margin=m, head=side, side=side) for side, m in enumerate((x, y))]

        matches = {"bc-1/h0": pair(1, 3), "bc-1/h1": pair(5, 3),
                   "bc-1/ref-2": pair(1, 3), "bc-1/ref-3": pair(5, 3)}
        for seed in (2, 3):
            for opponent in ("h0", "h1"):
                matches[f"ref-{seed}/{opponent}"] = pair(1, 1)
        report = summarize([dict(matches=matches)])
        self.assertEqual(report["combined"]["direct"], [3., 3., 3.])
        self.assertEqual(report["combined"]["gain"], [2., 2., 2.])
        self.assertNotIn("paired_seeds", report)

        matched = {"bc-1/h2": pair(3, 3), "bc-2/h2": pair(5, 5),
                   "ref-1/h2": pair(5, 5), "ref-2/h2": pair(1, 1)}
        paired = summarize([dict(matches=matched)])
        self.assertEqual(paired["combined"]["gain"][0], 1.)
        self.assertEqual(paired["paired_seeds"]["bc-1"]["gain"][0], -2.)
        self.assertEqual(paired["paired_seeds"]["bc-2"]["gain"][0], 4.)
