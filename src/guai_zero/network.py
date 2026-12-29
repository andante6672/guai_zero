"""Candidate-conditioned policy and team value for the six-player engine."""
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from torch import nn

from .encoder.features import (
    ACTION_DIM, CURRENT_SEATS, LAST_SEATS, STATE_DIM, action_features, observation_features, state_features,
)
from .game.action import Action
from .game.game_play import Observation
from .game.state import GameState


class PolicyValueNet(nn.Module):
    def __init__(self, hidden: int = 128, *, reveal: bool = True):
        super().__init__()
        self.hidden = hidden
        self.reveal = reveal
        self.state_embedding = nn.Sequential(nn.Linear(STATE_DIM, hidden), nn.ReLU(),
                                             nn.Linear(hidden, hidden), nn.ReLU())
        self.action_embedding = nn.Sequential(nn.Linear(ACTION_DIM, hidden), nn.ReLU(),
                                              nn.Linear(hidden, hidden))
        self.policy_bias = nn.Linear(hidden, 1)
        self.value_head = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(),
                                        nn.Linear(hidden, 1), nn.Tanh())

    def split_policy_bias(self) -> None:
        """Before constructing the optimizer, clone the action scorer for each table context."""
        if self.policy_bias.out_features == 3:
            return
        old = self.policy_bias
        split = nn.Linear(self.hidden, 3, device=old.weight.device, dtype=old.weight.dtype)
        with torch.no_grad():
            split.weight.copy_(old.weight.expand_as(split.weight))
            split.bias.copy_(old.bias.expand_as(split.bias))
        self.policy_bias = split

    def forward(self, states: torch.Tensor, actions: torch.Tensor, mask: torch.Tensor | None = None):
        state = self.state_embedding(states)
        action = self.action_embedding(actions)
        logits = (action * state.unsqueeze(1)).sum(dim=-1) / self.hidden ** 0.5
        bias = self.policy_bias(action)
        if bias.size(-1) == 3:
            # 0 = lead, 1 = teammate, 2 = opponent. No move is filtered.
            last = states[:, LAST_SEATS]
            team = states[:, CURRENT_SEATS].argmax(1) % 2
            context = torch.where(last.any(1), 1 + (team != last.argmax(1) % 2).long(), 0)
            bias = bias.gather(2, context[:, None, None].expand(-1, actions.size(1), 1))
        logits = logits + bias.squeeze(-1)
        if mask is not None:
            logits = logits.masked_fill(~mask, torch.finfo(logits.dtype).min)
        return logits, self.value_head(state).squeeze(-1)


class NetEvaluator:
    def __init__(self, model: PolicyValueNet, device: str = "cpu"):
        self.model = model.to(device).eval()
        self.device = device

    @torch.inference_mode()
    def __call__(self, state: GameState | Observation, actions: Sequence[Action]) -> tuple[np.ndarray, float]:
        if isinstance(state, Observation):
            if self.model.reveal or state.player != state.curr_player:
                raise ValueError("Use the acting player's observation with a hidden-information model")
            features = observation_features(state)
        else:
            if not self.model.reveal:
                raise ValueError("A hidden-information model requires a player observation")
            features = state_features(state)
        s = torch.from_numpy(features[None]).to(self.device)
        a = torch.from_numpy(action_features(actions)[None]).to(self.device)
        logits, value = self.model(s, a)
        return logits[0].softmax(-1).cpu().numpy(), float(value.item())


def save_checkpoint(path: str | Path, model: PolicyValueNet) -> None:
    version = 2 if model.policy_bias.out_features == 3 else 1
    torch.save({"version": version, "hidden": model.hidden, "reveal": model.reveal,
                "model": model.state_dict()}, path)


def load_checkpoint(path: str | Path, device: str = "cpu") -> PolicyValueNet:
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    if checkpoint["version"] not in (1, 2):
        raise ValueError("Unsupported Guai Zero checkpoint")
    model = PolicyValueNet(checkpoint["hidden"], reveal=checkpoint["reveal"])
    if checkpoint["version"] == 2:
        model.split_policy_bias()
    model.load_state_dict(checkpoint["model"])
    return model.to(device).eval()
