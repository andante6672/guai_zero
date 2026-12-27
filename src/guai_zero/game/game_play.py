"""Linear episode runner and player-visible observations."""
from dataclasses import dataclass

from .action import Action
from .card_basics import ComboType
from .game_engine import GameEngine, deal_cards
from .hand_code import HandVector
from .rule import DEFAULT_RULES, DGLZRule
from .state import GameState

__all__ = ["GamePlay", "Observation", "deal_cards"]


@dataclass(frozen=True, slots=True)
class Observation:
    player: int
    hand: HandVector
    sizes: tuple[int, ...]
    curr_player: int
    last_non_pass_player: int
    last_combo_type: ComboType | None
    last_key_rank_level: int
    n_passes: int
    finish_order: tuple[int, ...]
    history: tuple[tuple[int, Action], ...] = ()


class GamePlay:
    def __init__(self, rules: DGLZRule = DEFAULT_RULES):
        self.rules = rules
        self.engine = GameEngine(rules)
        self.cur_state: GameState | None = None
        self.history: list[tuple[int, Action]] = []

    def reset(self, seed: int = 0, leader: int = 0) -> GameState:
        self.cur_state = self.engine.create_initial_state(seed, leader)
        self.history.clear()
        return self.cur_state

    def _state(self) -> GameState:
        if self.cur_state is None:
            raise ValueError("Call reset before playing")
        return self.cur_state

    def observe(self, player: int | None = None) -> Observation:
        state = self._state()
        seat = state.curr_player if player is None else player
        if not 0 <= seat < len(state.hands):
            raise ValueError("Expected a seat from 0 to 5")
        return Observation(seat, state.hands[seat], state.sizes(), state.curr_player,
                           state.last_non_pass_player, state.last_combo_type, state.last_key_rank_level,
                           state.n_passes, state.finish_order, tuple(self.history))

    def step(self, action: Action) -> GameState:
        state = self._state()
        self.cur_state = self.engine.apply_action(state, action)
        self.history.append((state.curr_player, action))
        return self.cur_state

    def get_legal_actions(self) -> list[Action]:
        return self.engine.get_legal_actions(self._state())

    def run_episode(self, action_selector, seed: int = 0, leader: int = 0) -> tuple[int, int]:
        state = self.reset(seed, leader)
        while not state.terminal:
            action = action_selector(self.observe(), self.get_legal_actions())
            state = self.step(action)
        assert state.scores is not None
        return state.scores
