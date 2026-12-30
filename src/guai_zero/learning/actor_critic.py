"""On-policy team updates from whole games played with observable information."""
from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import replace

import numpy as np
import torch
from torch.nn import functional as F

from guai_zero.game import Action, GamePlay, Observation
from guai_zero.game.state import GameState
from guai_zero.network import NetEvaluator, PolicyValueNet
from guai_zero.train import make_batch
from guai_zero.training_data import Sample


def opponent_baselines(returns: np.ndarray, opponents: np.ndarray) -> np.ndarray:
    """Mean of the other deals against this opponent, with equal weight per deal."""
    returns = np.asarray(returns, dtype=np.float64)
    opponents = np.asarray(opponents)
    if opponents.shape != (len(returns),):
        raise ValueError("Expected one opponent per deal")
    result = np.empty_like(returns)
    for label in np.unique(opponents):
        group = opponents == label
        own = returns[group]
        if len(own) < 2:
            raise ValueError("An opponent needs at least two deals")
        result[group] = (own.sum(axis=0) - own) / (len(own) - 1)
    return result


def sample_game(
    env: GamePlay, actor: NetEvaluator, opponent: Callable[[Observation, list[Action]], Action],
    *, seed: int, team: int, rng: np.random.Generator, leader: int | None = None,
    critic_states: list[GameState] | None = None,
) -> list[Sample]:
    """Keep only the acting team's choices. One-hot policy identifies the action actually played."""
    if team not in (0, 1) or actor.model.reveal:
        raise ValueError("Expected a hidden actor and team 0 or 1")
    env.reset(seed, leader=seed % 6 if leader is None else leader)
    return sample_continuation(env, actor, opponent, team=team, rng=rng, critic_states=critic_states)


def sample_continuation(
    env: GamePlay, actor: NetEvaluator, opponent: Callable[[Observation, list[Action]], Action],
    *, team: int, rng: np.random.Generator,
    critic_states: list[GameState] | None = None,
) -> list[Sample]:
    """Continue a prepared game, including the current action, without resetting its history."""
    state = env.cur_state
    if state is None or team not in (0, 1) or actor.model.reveal:
        raise ValueError("Expected a prepared game, hidden actor and team 0 or 1")
    trajectory = []
    while not state.terminal:
        actions = env.get_legal_actions()
        if len(actions) == 1:
            action = actions[0]
        elif state.team() != team:
            action = opponent(env.observe(), actions)
        else:
            # Only the training critic receives these immutable pre-action snapshots.
            if critic_states is not None:
                critic_states.append(state)
            observation = replace(env.observe(), history=())
            probs, _ = actor(observation, actions)
            weights = probs.astype(np.float64)
            chosen = rng.choice(len(actions), p=weights / weights.sum())
            action = actions[chosen]
            selection = np.zeros_like(probs)
            selection[chosen] = 1
            trajectory.append((observation, tuple(actions), selection))
        state = env.step(action)
    reward = state.value(team)
    return [Sample(obs, moves, selected, reward) for obs, moves, selected in trajectory]


def update(
    model: PolicyValueNet, optimizer: torch.optim.Optimizer, samples: Sequence[Sample], *,
    value_only: bool = False, policy_baselines: np.ndarray | None = None,
) -> dict[str, float]:
    """One optimizer step per fresh rollout batch. Accumulate gradients in width buckets."""
    if model.reveal or not samples or any(not isinstance(row.position, Observation) for row in samples):
        raise ValueError("Expected nonempty observation-only rollouts and a hidden model")
    order = sorted(range(len(samples)), key=lambda i: len(samples[i].actions))
    rows = [samples[i] for i in order]
    if policy_baselines is not None:
        if policy_baselines.shape != (len(rows),) or not np.isfinite(policy_baselines).all():
            raise ValueError("Expected one finite policy baseline per decision")
        policy_baselines = policy_baselines[order]
    model.train()
    optimizer.zero_grad(set_to_none=True)
    policy_total = value_total = 0.0
    device = next(model.parameters()).device
    # Bound padding even when a five-card lead has thousands of legal realizations.
    end = len(rows)
    while end:
        start = max(0, end - min(64, max(1, 16384 // len(rows[end - 1].actions))))
        states, actions, selected, mask, returns = (
            tensor.to(device) for tensor in make_batch(rows[start:end]))
        if not torch.all((selected == 0) | (selected == 1)) or not torch.all(selected.sum(1) == 1):
            raise ValueError("Expected one selected action per decision")
        logits, values = model(states, actions, mask)
        logp = F.log_softmax(logits, dim=-1).gather(1, selected.argmax(1, keepdim=True)).squeeze(1)
        baseline = (values.detach() if policy_baselines is None else
                    torch.as_tensor(policy_baselines[start:end], dtype=values.dtype, device=device))
        policy = -((returns - baseline) * logp).sum() / len(rows)
        value = (returns - values).square().sum() / len(rows)
        loss = value if value_only else value + policy
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite actor-critic loss")
        loss.backward()
        policy_total += policy.item()
        value_total += value.item()
        end = start
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 5, error_if_nonfinite=True)
    optimizer.step()
    model.eval()
    return dict(policy=policy_total, value=value_total, grad_norm=norm.item())
