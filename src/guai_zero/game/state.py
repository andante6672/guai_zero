from __future__ import annotations

from dataclasses import dataclass

from .card_basics import ComboType
from .hand_code import HandVector, hand_size


@dataclass(frozen=True, slots=True)
class GameState:
    hands: tuple[HandVector, ...]
    active_players: tuple[int, ...]
    curr_player: int
    last_non_pass_player: int = -1
    last_combo_type: ComboType | None = None
    last_key_rank_level: int = -1
    n_passes: int = 0
    terminal: bool = False
    finish_order: tuple[int, ...] = ()
    scores: tuple[int, int] | None = None

    def team(self, player: int | None = None) -> int:
        seat = self.curr_player if player is None else player
        if not 0 <= seat < len(self.hands):
            raise ValueError("No acting seat")
        return seat % 2

    def sizes(self) -> tuple[int, ...]:
        return tuple(map(hand_size, self.hands))

    @property
    def head(self) -> int | None:
        return self.finish_order[0] if self.finish_order else None

    @property
    def winner(self) -> int | None:
        if self.scores is None or self.scores[0] == self.scores[1]:
            return None
        return int(self.scores[1] > self.scores[0])

    def value(self, team: int) -> float:
        if self.scores is None:
            raise ValueError("Only terminal states have a return")
        return (self.scores[team] - self.scores[1 - team]) / 8

    def get_legal_moves(self):
        from .game_engine import GameEngine

        return GameEngine().get_legal_actions(self)
