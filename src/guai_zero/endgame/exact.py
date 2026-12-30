"""Bounded perfect-information minimax for six-player endgames."""
from contextlib import contextmanager
from dataclasses import dataclass
from functools import lru_cache
from typing import Sequence

from guai_zero.game import Action, GameEngine, GameState


class ExactSearchBudgetExceeded(ValueError):
    """The exact result could not be certified within the node budget."""


@dataclass(frozen=True, slots=True)
class Solution:
    final_state: GameState
    line: tuple[tuple[int, Action], ...]
    visited: int | None = None


@dataclass(frozen=True, slots=True)
class RootProof:
    margin: int
    action: Action | None
    visited: int


def solve_root_alpha_beta(engine: GameEngine, initial: GameState, *, max_nodes: int) -> RootProof:
    """Certify the team-0 margin and first optimal root move in engine order."""
    if max_nodes < 1:
        raise ValueError("Exact search node budget must be positive")
    bounds: dict[GameState, tuple[int, int]] = {}
    visited = 0

    def search(state: GameState, alpha: int, beta: int) -> tuple[int, Action | None]:
        nonlocal visited
        lower, upper = bounds.get(state, (-8, 8))
        # Reuse a cutoff only when it proves the result in the current window.
        if lower == upper or lower >= beta:
            return lower, None
        if upper <= alpha:
            return upper, None
        if visited >= max_nodes:
            raise ExactSearchBudgetExceeded(f"Exact search exceeded {max_nodes} positions")
        visited += 1
        if state.scores is not None:
            margin = state.scores[0] - state.scores[1]
            bounds[state] = (margin, margin)
            return margin, None

        # The window always uses team-0 scores. The actor need not change teams.
        sign = 1 if state.team() == 0 else -1
        start_alpha, start_beta = alpha, beta
        best, selected = -9, None
        for action in engine.get_legal_actions(state):
            margin, _ = search(engine.apply_action(state, action), alpha, beta)
            if sign * margin > best:
                best, selected = sign * margin, action
            if best == 8:
                break
            if sign == 1:
                alpha = max(alpha, best)
            else:
                beta = min(beta, -best)
            if alpha >= beta:
                break
        if selected is None:
            raise ValueError("Nonterminal position has no legal move")

        margin = sign * best
        if margin <= start_alpha:
            upper = min(upper, margin)
        elif margin >= start_beta:
            lower = max(lower, margin)
        else:
            lower = upper = margin
        bounds[state] = (lower, upper)
        return margin, selected

    try:
        margin, action = search(initial, -9, 9)
    finally:
        bounds.clear()
    return RootProof(margin, action, visited)


@contextmanager
def _search_session(engine: GameEngine, max_nodes: int):
    if max_nodes < 1:
        raise ValueError("Exact search node budget must be positive")
    visited = 0

    @lru_cache(maxsize=None)
    def search(state: GameState) -> tuple[int, Action | None]:
        nonlocal visited
        if visited >= max_nodes:
            raise ExactSearchBudgetExceeded(f"Exact search exceeded {max_nodes} positions")
        visited += 1
        if state.scores is not None:
            return state.scores[0] - state.scores[1], None
        sign = 1 if state.team() == 0 else -1
        best, selected = -9, None
        for action in engine.get_legal_actions(state):
            margin, _ = search(engine.apply_action(state, action))
            if sign * margin > best:
                best, selected = sign * margin, action
                if best == 8:
                    break
        if selected is None:
            raise ValueError("Nonterminal position has no legal move")
        return sign * best, selected

    try:
        yield search
    finally:
        search.cache_clear()


def solve_exact(engine: GameEngine, initial: GameState, *, max_nodes: int = 200_000) -> Solution:
    """Return a principal variation and exact final score."""
    state = initial
    line = []
    with _search_session(engine, max_nodes) as search:
        while not state.terminal:
            _, action = search(state)
            assert action is not None
            line.append((state.curr_player, action))
            state = engine.apply_action(state, action)
        return Solution(state, tuple(line), search.cache_info().currsize)


def exact_score(engine: GameEngine, state: GameState, *, max_nodes: int) -> tuple[int, int]:
    """Return the certified team-0 score margin and visited node count."""
    with _search_session(engine, max_nodes) as search:
        margin, _ = search(state)
        return margin, search.cache_info().currsize


def exact_root_actions(
    engine: GameEngine, state: GameState, actions: Sequence[Action], *,
    max_nodes: int, collect_ties: bool = False,
) -> set[Action]:
    """Certify the best action, then use any remaining budget to confirm ties."""
    with _search_session(engine, max_nodes) as search:
        best_margin, selected = search(state)
        if selected is None:
            return set()
        optimal = {selected}
        if collect_ties:
            for action in actions:
                if action == selected:
                    continue
                try:
                    margin, _ = search(engine.apply_action(state, action))
                except ExactSearchBudgetExceeded:
                    break
                if margin == best_margin:
                    optimal.add(action)
        return optimal
