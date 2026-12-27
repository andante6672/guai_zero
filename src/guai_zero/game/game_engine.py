"""Pure six-player transitions, shared by episodes and search."""
from collections import Counter
from dataclasses import replace
from random import Random
from typing import Sequence

from .action import Action, PASS
from .card_basics import Card, DECK52, DECK54, Hand
from .combo_generator import build_catalog, get_legal_actions
from .hand_code import compress_hand, subtract
from .rule import DEFAULT_RULES, DGLZRule
from .state import GameState


def deal_cards(
    n_decks: int, n_piles: int, seed: int = 0, *,
    pile_sizes: list[int] | None = None, joker_included: bool = True,
) -> list[list[Card]]:
    if n_decks < 1 or n_piles < 1:
        raise ValueError("Deck and pile counts must be positive")
    deck = list(DECK54 if joker_included else DECK52) * n_decks
    if pile_sizes is None:
        size, remainder = divmod(len(deck), n_piles)
        if remainder:
            raise ValueError("Uneven deal requires pile_sizes")
        pile_sizes = [size] * n_piles
    if len(pile_sizes) != n_piles or any(size < 0 for size in pile_sizes) or sum(pile_sizes) != len(deck):
        raise ValueError("Pile sizes do not match the deck")
    Random(seed).shuffle(deck)
    piles = []
    start = 0
    for size in pile_sizes:
        piles.append(deck[start:start + size])
        start += size
    return piles


class GameEngine:
    def __init__(self, rules: DGLZRule = DEFAULT_RULES):
        self.rules = rules

    def deal_cards(self, seed: int = 0) -> list[list[Card]]:
        return deal_cards(**self.rules.get_deal_params(), seed=seed)

    def build_player_catalogs(self, hands: Sequence[Hand]):
        return tuple(build_catalog(compress_hand(hand), self.rules) for hand in hands)

    def create_initial_state(self, seed: int = 0, leader: int = 0) -> GameState:
        return self.from_hands(self.deal_cards(seed), leader)

    def from_hands(
        self, hands: Sequence[Hand], leader: int = 0, *, finish_order: tuple[int, ...] = (),
        last_player: int = -1, last_action: Action | None = None, n_passes: int = 0,
    ) -> GameState:
        """Construct a full deal or a validated partial-deal endgame."""
        players = self.rules.n_players
        finish_order = tuple(finish_order)
        if len(hands) != players or any(len(hand) > 27 for hand in hands):
            raise ValueError("Expected six hands of at most 27 cards")
        encoded = tuple(compress_hand(hand) for hand in hands)
        active = tuple(seat if any(hand) else -1 for seat, hand in enumerate(encoded))
        if len(finish_order) != len(set(finish_order)) or set(finish_order) != {
            seat for seat, marker in enumerate(active) if marker == -1
        }:
            raise ValueError("Finish order must describe every empty seat exactly once")
        counts = [0, 0]
        for seat in finish_order[:-1]:
            counts[seat % 2] += 1
        if max(counts) == 3:
            raise ValueError("The game must stop when the first team runs out of cards")
        scores = self.rules.score(finish_order[0], active) if finish_order else None
        terminal = scores is not None
        if not terminal and (not 0 <= leader < players or active[leader] == -1):
            raise ValueError("Leader must be an active seat")

        inventory = Counter(card for hand in hands for card in hand)
        last_type, last_level = None, -1
        if last_action is not None:
            summary = self.rules.classify(last_action.cards)
            if (summary is None or summary != (last_action.combo_type, last_action.key_rank_level)
                    or last_action.is_pass or not 0 <= last_player < players):
                raise ValueError("Invalid last played action")
            last_type, last_level = summary
            inventory.update(last_action.physical_cards())
            threshold = sum(seat != -1 for seat in active) - int(active[last_player] != -1)
            if not 0 <= n_passes < threshold or (not terminal and leader == last_player):
                raise ValueError("Invalid responding seat or pass count")
            if not terminal:
                expected = last_player
                for _ in range(n_passes + 1):
                    expected = self._next_active(active, expected)
                if leader != expected:
                    raise ValueError("Responding seat is inconsistent with the last play and passes")
        elif last_player != -1 or n_passes != 0:
            raise ValueError("Passes and last seat require a table action")
        if any(count > self.rules.n_decks for count in inventory.values()):
            raise ValueError("Cards exceed the three-deck inventory")
        return GameState(encoded, active, -1 if terminal else leader, last_player, last_type,
                         last_level, n_passes, terminal, finish_order, scores)

    def get_legal_actions(self, state: GameState) -> list[Action]:
        if state.terminal:
            return []
        return get_legal_actions(state.hands[state.curr_player], state.last_combo_type,
                                 state.last_key_rank_level, self.rules)

    @staticmethod
    def _next_active(active: tuple[int, ...], seat: int) -> int:
        for offset in range(1, len(active) + 1):
            candidate = (seat + offset) % len(active)
            if active[candidate] != -1:
                return candidate
        raise ValueError("There is no active seat")

    def apply_action(self, state: GameState, action: Action) -> GameState:
        if state.terminal:
            raise ValueError("Cannot act in a terminal state")
        player = state.curr_player
        active = state.active_players
        if action.is_pass:
            if action != PASS or state.last_combo_type is None:
                raise ValueError("Pass is only legal when responding")
            passes = state.n_passes + 1
            last = state.last_non_pass_player
            last_active = active[last] != -1
            required = sum(seat != -1 for seat in active) - int(last_active)
            if passes == required:
                leader = last if last_active else self._next_active(active, last)
                return replace(state, curr_player=leader, last_non_pass_player=-1,
                               last_combo_type=None, last_key_rank_level=-1, n_passes=0)
            return replace(state, curr_player=self._next_active(active, player), n_passes=passes)

        hand = subtract(state.hands[player], action.cards)
        summary = self.rules.classify(action.cards)
        if summary is None or summary != (action.combo_type, action.key_rank_level):
            raise ValueError("Action summary does not match its physical cards")
        if not self.rules.beats(*summary, state.last_combo_type, state.last_key_rank_level):
            raise ValueError("Action does not beat the table")
        hands = list(state.hands)
        hands[player] = hand
        finish_order = state.finish_order
        scores = None
        if not any(hand):
            active = active[:player] + (-1,) + active[player + 1:]
            finish_order += (player,)
            scores = self.rules.score(finish_order[0], active)
        terminal = scores is not None
        return GameState(tuple(hands), active, -1 if terminal else self._next_active(active, player),
                         player, *summary, 0, terminal, finish_order, scores)

    @staticmethod
    def is_terminal(state: GameState) -> bool:
        return state.terminal

    @staticmethod
    def get_winner(state: GameState) -> int | None:
        return state.winner
