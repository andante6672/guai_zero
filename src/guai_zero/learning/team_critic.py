"""Training-only team return baseline. No policy logits or action inputs."""
from collections.abc import Sequence

import numpy as np
import torch
from torch import nn

from guai_zero.encoder.features import N_FACES, N_SEATS, STATE_DIM, state_features
from guai_zero.game.state import GameState

MODES = ("self", "team", "full")
HAND_END = N_SEATS * N_FACES


def team_features(state: GameState) -> np.ndarray:
    """Rotate all seats so the actor is 0 and its teammates are 2 and 4."""
    if state.terminal or not 0 <= state.curr_player < N_SEATS:
        raise ValueError("Expected a nonterminal pre-action state")
    x = state_features(state)
    seat = state.curr_player
    if seat:
        hands = x[:HAND_END].reshape(N_SEATS, N_FACES)
        public = x[HAND_END:HAND_END + 5 * N_SEATS].reshape(5, N_SEATS)
        hands[:] = np.roll(hands, -seat, axis=0)
        public[:] = np.roll(public, -seat, axis=1)
    return x


class TeamCritic(nn.Module):
    """Predict team return minus the opponent-group baseline from a pre-action state."""

    def __init__(self, mode: str):
        super().__init__()
        if mode not in MODES:
            raise ValueError("Expected self, team or full visibility")
        self.mode = mode
        visible = [i == 0 or mode == "full" or (mode == "team" and i % 2 == 0)
                   for i in range(N_SEATS)]
        self.register_buffer("visible", torch.tensor(visible).reshape(1, N_SEATS, 1), persistent=False)
        self.hand = nn.Sequential(nn.Linear(N_FACES, 16), nn.ReLU())
        self.value = nn.Sequential(nn.Linear(16 * N_SEATS + STATE_DIM - HAND_END, 64), nn.ReLU(),
                                   nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        hands = x[:, :HAND_END].reshape(-1, N_SEATS, N_FACES)
        encoded = self.hand(hands.masked_fill(~self.visible, 0)).flatten(1)
        return self.value(torch.cat((encoded, x[:, HAND_END:]), dim=1)).squeeze(1)

    @torch.inference_mode()
    def predict(self, states: Sequence[GameState]) -> np.ndarray:
        x = torch.from_numpy(np.stack([team_features(s) for s in states]))
        return self(x).numpy()
