"""Candidate-conditioned policy and team value for the six-player engine."""
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from torch import nn

from .encoder.features import (
    ACTION_DIM, CURRENT_SEATS, LAST_SEATS, N_FACES, N_SEATS, STATE_DIM,
    action_features, observation_features, state_features,
)
from .game.action import Action
from .game.game_play import Observation
from .game.state import GameState


def remaining_faces(states: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
    """Acting seat's physical counts after each candidate, still in thirds."""
    hands = states[:, :N_SEATS * N_FACES].reshape(-1, N_SEATS, N_FACES)
    own = torch.bmm(states[:, CURRENT_SEATS].unsqueeze(1), hands)
    return own - actions[..., :N_FACES]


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
        self.register_parameter("context_weights", None)
        self.pass_head: nn.Linear | None = None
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

    def enable_context_weights(self) -> None:
        """Zero initialization preserves all existing action scores."""
        if self.context_weights is None:
            self.context_weights = nn.Parameter(self.policy_bias.weight.new_zeros((3, 3)))

    def enable_pass_head(self) -> None:
        """Learn pass log odds from the state, separately for teammate and opponent leads."""
        if self.pass_head is None:
            weight = self.policy_bias.weight
            self.pass_head = nn.Linear(self.hidden, 2, device=weight.device, dtype=weight.dtype)

    @property
    def uses_remaining_hand(self) -> bool:
        return self.action_embedding[0].in_features == ACTION_DIM + N_FACES

    def enable_remaining_hand(self) -> None:
        """Append zero-weight input columns before creating the optimizer."""
        if self.uses_remaining_hand:
            return
        old = self.action_embedding[0]
        layer = nn.Linear(ACTION_DIM + N_FACES, self.hidden,
                          device=old.weight.device, dtype=old.weight.dtype)
        with torch.no_grad():
            layer.weight[:, :ACTION_DIM].copy_(old.weight)
            layer.weight[:, ACTION_DIM:].zero_()
            layer.bias.copy_(old.bias)
        self.action_embedding[0] = layer

    def forward(self, states: torch.Tensor, actions: torch.Tensor, mask: torch.Tensor | None = None,
                *, residual: torch.Tensor | None = None, return_embeddings: bool = False):
        state = self.state_embedding(states)
        inputs = (torch.cat((actions, remaining_faces(states, actions)), dim=-1)
                  if self.uses_remaining_hand else actions)
        action = self.action_embedding(inputs)
        interaction = action * state.unsqueeze(1)
        logits = interaction.sum(dim=-1) / self.hidden ** 0.5
        if residual is not None:
            # A separate linear readout of the frozen state/action interaction.
            # Center over legal moves and bound the scale of each perturbation.
            if mask is None:
                center = interaction.mean(1, keepdim=True)
            else:
                total = interaction.masked_fill(~mask.unsqueeze(-1), 0).sum(1, keepdim=True)
                center = total / mask.sum(1).clamp_min(1)[:, None, None]
            features = nn.functional.normalize(interaction - center, dim=-1)
            logits = logits + nn.functional.linear(features, residual)
        bias = self.policy_bias(action)
        if bias.size(-1) == 3 or self.context_weights is not None or self.pass_head is not None:
            # 0 = lead, 1 = teammate, 2 = opponent. No move is filtered.
            last = states[:, LAST_SEATS]
            team = states[:, CURRENT_SEATS].argmax(1) % 2
            context = torch.where(last.any(1), 1 + (team != last.argmax(1) % 2).long(), 0)
            if bias.size(-1) == 3:
                bias = bias.gather(2, context[:, None, None].expand(-1, actions.size(1), 1))
            if self.context_weights is not None:
                # Physical counts are encoded in thirds. The first combo slot denotes pass.
                count = actions[:, :, :N_FACES].sum(-1) / 2
                passed = actions[:, :, N_FACES]
                rank = actions[:, :, -1] - 0.5 * (1 - passed)
                features = torch.stack((count, rank, passed), dim=-1)
                logits = logits + (features * self.context_weights[context, None, :]).sum(-1)
        logits = logits + bias.squeeze(-1)
        if mask is not None:
            logits = logits.masked_fill(~mask, torch.finfo(logits.dtype).min)
        if self.pass_head is not None:
            passed = actions[..., N_FACES].bool()
            if mask is not None:
                passed = passed & mask
            gate = self.pass_head(state).gather(1, (context == 2).long()[:, None])
            # Softmax then gives sigmoid(gate) to PASS and distributes the rest
            # over legal plays. On a lead there is no PASS to replace.
            plays = logits.masked_fill(passed, torch.finfo(logits.dtype).min)
            normalizer = plays.logsumexp(1, keepdim=True)
            has_play = (~passed if mask is None else mask & ~passed).any(1, keepdim=True)
            logits = torch.where(passed, gate + normalizer.masked_fill(~has_play, 0), logits)
        value = self.value_head(state).squeeze(-1)
        if return_embeddings:
            return logits, value, state, action
        return logits, value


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
    if model.context_weights is not None:
        version = 3
    if model.uses_remaining_hand:
        version = 4
    if model.pass_head is not None:
        version = 5
    torch.save({"version": version, "hidden": model.hidden, "reveal": model.reveal,
                "model": model.state_dict()}, path)


def load_checkpoint(path: str | Path, device: str = "cpu") -> PolicyValueNet:
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    if checkpoint["version"] not in (1, 2, 3, 4, 5):
        raise ValueError("Unsupported Guai Zero checkpoint")
    model = PolicyValueNet(checkpoint["hidden"], reveal=checkpoint["reveal"])
    if checkpoint["model"]["policy_bias.weight"].shape[0] == 3:
        model.split_policy_bias()
    if "context_weights" in checkpoint["model"]:
        model.enable_context_weights()
    if checkpoint["model"]["action_embedding.0.weight"].shape[1] == ACTION_DIM + N_FACES:
        model.enable_remaining_hand()
    if checkpoint["version"] == 5:
        model.enable_pass_head()
    model.load_state_dict(checkpoint["model"])
    return model.to(device).eval()
