"""Expand compact game data into floating point matrices only at model boundaries."""
from typing import Sequence

import numpy as np

from ..game.action import Action
from ..game.card_basics import DECK54, N_RANKS, N_RANKS_NO_JOKERS, ComboType
from ..game.game_play import Observation
from ..game.hand_code import HandVector, SUIT_COUNTS, patch_entries
from ..game.rule import FIVE_TYPES, SIMPLE_TYPES
from ..game.state import GameState

N_SEATS = 6
N_FACES = len(DECK54)
COMBOS = (None, *SIMPLE_TYPES.values(), *FIVE_TYPES)
COMBO_INDEX = {combo: index for index, combo in enumerate(COMBOS)}
ACTION_DIM = N_FACES + len(COMBOS) + 1
STATE_DIM = N_SEATS * N_FACES + N_SEATS * 5 + len(COMBOS) + 2
# Seats are one-hot. The last seat is all zeros on a fresh lead.
CURRENT_SEATS = slice(N_SEATS * (N_FACES + 3), N_SEATS * (N_FACES + 4))
LAST_SEATS = slice(N_SEATS * (N_FACES + 4), N_SEATS * (N_FACES + 5))
_SUIT_COUNTS = np.asarray(SUIT_COUNTS, dtype=np.float32) / 3


def _features(
    hands: tuple[HandVector | None, ...], sizes: tuple[int, ...], viewer: int, current: int,
    last_seat: int, combo: ComboType | None, level: int, passes: int, finish_order: tuple[int, ...],
) -> np.ndarray:
    out = np.zeros(STATE_DIM, dtype=np.float32)
    faces = out[:N_SEATS * N_FACES].reshape(N_SEATS, N_FACES)
    for seat, hand in enumerate(hands):
        if hand is not None:
            packed = np.frombuffer(hand, dtype=np.uint8)
            faces[seat, :-2] = _SUIT_COUNTS[packed[:-2]].ravel()
            faces[seat, -2:] = packed[-2:] / 3
    info = out[N_SEATS * N_FACES:N_SEATS * (N_FACES + 5)].reshape(5, N_SEATS)
    info[0] = np.asarray(sizes) / 27
    for place, seat in enumerate(finish_order, start=1):
        info[1, seat] = place / N_SEATS
    for row, seat in enumerate((viewer, current, last_seat), start=2):
        if seat >= 0:
            info[row, seat] = 1
    out[N_SEATS * (N_FACES + 5) + COMBO_INDEX[combo]] = 1
    out[-2:] = (level + 1) / N_RANKS, passes / (N_SEATS - 1)
    return out


def state_features(state: GameState) -> np.ndarray:
    return _features(state.hands, state.sizes(), state.curr_player, state.curr_player,
                     state.last_non_pass_player, state.last_combo_type, state.last_key_rank_level,
                     state.n_passes, state.finish_order)


def observation_features(observation: Observation) -> np.ndarray:
    hands = tuple(observation.hand if seat == observation.player else None for seat in range(N_SEATS))
    return _features(hands, observation.sizes, observation.player, observation.curr_player,
                     observation.last_non_pass_player, observation.last_combo_type,
                     observation.last_key_rank_level, observation.n_passes, observation.finish_order)


def action_features(actions: Sequence[Action]) -> np.ndarray:
    out = np.zeros((len(actions), ACTION_DIM), dtype=np.float32)
    for row, action in zip(out, actions):
        for rank, count in patch_entries(action.cards):
            if rank < N_RANKS_NO_JOKERS:
                row[rank * 4:rank * 4 + 4] = _SUIT_COUNTS[count]
            else:
                row[N_FACES - 2 + rank - N_RANKS_NO_JOKERS] = count / 3
        row[N_FACES + COMBO_INDEX[action.combo_type]] = 1
        row[-1] = (action.key_rank_level + 1) / N_RANKS
    return out
