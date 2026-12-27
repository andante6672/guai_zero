"""Compact self-play sample records and their on-disk format."""
from dataclasses import dataclass
from pathlib import Path
import pickle

import numpy as np

from .game.action import Action
from .game.game_play import Observation
from .game.state import GameState


@dataclass(frozen=True, slots=True)
class Sample:
    position: GameState | Observation
    actions: tuple[Action, ...]
    policy: np.ndarray
    value: float


def save_samples(path: str | Path, samples: list[Sample]) -> None:
    with Path(path).open("wb") as file:
        pickle.dump((1, samples), file, protocol=pickle.HIGHEST_PROTOCOL)


def load_samples(path: str | Path) -> list[Sample]:
    """Read a trusted sample file produced by this module."""
    with Path(path).open("rb") as file:
        version, samples = pickle.load(file)
    if version != 1 or not samples:
        raise ValueError("Expected a nonempty Guai Zero sample file, version 1")
    return samples
