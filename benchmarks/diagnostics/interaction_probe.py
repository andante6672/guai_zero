"""Fit opposite unit corrections on matched legal moves. Never save fitted weights."""
import json

import torch

from benchmarks.training.action_control import PARENT, ROOT, SEEDS, TRAIN_START, VARIANTS
from benchmarks.training.conditional_pilot import ConditionalPolicy, GamePlay, LR, setup
from guai_zero.game.card_basics import ComboType


def paired_inputs(parent):
    """Same hand leading or responding to the previous seat's lowest single."""
    env = GamePlay()
    states, actions, deals = [], [], []
    for deal in range(TRAIN_START, TRAIN_START + 32):
        seat = deal % 6
        env.reset(deal, seat)
        lead, moves = env.observe(), env.get_legal_actions()
        env.reset(deal, (seat - 1) % 6)
        singles = [m for m in env.get_legal_actions() if m.combo_type == ComboType.SINGLE]
        env.step(min(singles, key=lambda m: m.key_rank_level))
        reply = env.observe()
        common = set(env.get_legal_actions())
        choices = [m for m in moves if m.combo_type == ComboType.SINGLE and m in common]
        if not choices:
            continue
        d = parent.scores(lead, choices, return_embeddings=True)[-1]
        split = {m.key_rank_level: m for m, count in zip(choices, d) if count == 1}
        if len(split) < 2:
            continue
        pair = [split[min(split)], split[max(split)]]
        for obs in (lead, reply):
            _, _, s, a, d = parent.scores(obs, pair, return_embeddings=True)
            if not (d == 1).all() or (obs is reply and not torch.equal(a, actions[-1])):
                raise ValueError("Expected identical split actions in both contexts")
            states.append(s.expand_as(a))
            actions.append(a)
        deals.append(deal)
    return torch.cat(states), torch.cat(actions), deals


def probe(seed):
    base, _, _ = setup(PARENT, seed, "S", .3)
    state, action, deals = paired_inputs(base.parent)
    target = torch.tensor([.1, -.1]).repeat(len(deals))
    d = torch.ones(len(action))
    result = dict(deals=deals, rms=[x.square().mean().sqrt().item()
                                   for x in (state, action, state * action)])
    for variant in (*VARIANTS, "I128-unscaled", "I128"):
        torch.manual_seed(seed)
        actor = ConditionalPolicy(base.parent, variant.split("-")[0], .3)
        optimizer = torch.optim.Adam(actor.head.parameters(), lr=LR)
        stats = dict(parameters=sum(p.numel() for p in actor.head.parameters()))
        for step in range(201):
            if variant == "I128-unscaled":
                scores = actor.head(torch.cat((state * action, action, d[:, None]), -1))
            else:
                scores = actor.unit_correction(state, action, d)
            scores = scores.view(-1, 2)
            gap = scores[:, 0] - scores[:, 1]
            loss = (gap - target).square().mean()
            if step in (0, 1, 20, 50, 200):
                stats[step] = dict(rmse=loss.detach().sqrt().item(),
                                   both_correct=int(((gap * target) > 0).view(-1, 2).all(1).sum()))
            if step == 200:
                break
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if step < 2:
                stats[step]["grad_output"] = actor.head[-1].weight.grad.norm().item()
                stats[step]["grad_first"] = actor.head[0].weight.grad.norm().item()
            optimizer.step()
        result[variant] = stats
    return result


if __name__ == "__main__":
    torch.set_num_threads(1)
    out = ROOT / "b22-probe"
    out.mkdir(parents=True, exist_ok=True)
    report = json.dumps({s: probe(s) for s in SEEDS}, indent=2, allow_nan=False)
    (out / "probe.json").write_text(report, encoding="utf8")
    print(report)
