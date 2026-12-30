"""Bounded exact search for roots and leaves in perfect-information endgames."""
from argparse import ArgumentParser, ArgumentTypeError, Namespace

import numpy as np

from guai_zero.endgame.exact import ExactSearchBudgetExceeded, exact_root_actions, exact_score, solve_root_alpha_beta
from ..game import Action, GameEngine, GameState
from .run import MCTS

MAX_ENDGAME_CARDS = 12
MAX_ENDGAME_ACTIONS = 12
DEFAULT_ENDGAME_NODES = 6000
ENDGAME_CARD_LIMITS = (MAX_ENDGAME_CARDS, 14, 16)
MAX_EARLY_ENDGAME_ACTIONS = 10
EARLY_ENDGAME_NODES = 9000


def _positive_nodes(text: str) -> int:
    try:
        count = int(text)
    except ValueError as exc:
        raise ArgumentTypeError("Expected a positive integer node budget") from exc
    if count < 1:
        raise ArgumentTypeError("Expected a positive integer node budget")
    return count


def add_endgame_option(parser: ArgumentParser) -> None:
    parser.add_argument(
        "--exact-endgame", nargs="?", const=DEFAULT_ENDGAME_NODES, type=_positive_nodes, metavar="NODES",
        help="Enable exact endgame takeover and optionally set the node budget for roots "
             "with at most 12 cards (default: 6000 nodes, 2–12 legal actions)",
    )
    parser.add_argument(
        "--exact-endgame-cards", type=int, choices=ENDGAME_CARD_LIMITS,
        help="Enable exact endgame takeover up to this total card count. Above 12 cards, "
             "use alpha-beta with 9000 nodes and 2–10 legal actions",
    )


class ExactLeafSolver:
    """Share a bounded exact-search budget across the leaves of one MCTS decision."""

    def __init__(
        self, engine: GameEngine, *, max_nodes: int = 6000, max_nodes_per_leaf: int = 1500,
        max_cards: int = MAX_ENDGAME_CARDS,
    ):
        if min(max_nodes, max_nodes_per_leaf, max_cards) < 1:
            raise ValueError("Exact leaf node budgets and card limit must be positive")
        self.engine = engine
        self.max_nodes = max_nodes
        self.max_nodes_per_leaf = max_nodes_per_leaf
        self.max_cards = max_cards
        self.visited = 0
        self.attempted = 0
        self.solved = 0

    def __call__(self, state: GameState) -> float | None:
        budget = min(self.max_nodes - self.visited, self.max_nodes_per_leaf)
        if budget <= 0 or sum(state.sizes()) > self.max_cards:
            return None
        self.attempted += 1
        try:
            margin, used = exact_score(self.engine, state, max_nodes=budget)
        except ExactSearchBudgetExceeded:
            self.visited += budget
            return None
        self.visited += used
        self.solved += 1
        return margin / 8


class ExactEndgameSearch:
    """Use exact decisions when certified and otherwise delegate to MCTS."""

    def __init__(
        self, search: MCTS, max_nodes: int = DEFAULT_ENDGAME_NODES, *,
        max_cards: int = MAX_ENDGAME_CARDS, collect_ties: bool = False,
    ):
        if max_nodes < 1:
            raise ValueError("Exact search node budget must be positive")
        if max_cards not in ENDGAME_CARD_LIMITS:
            raise ValueError("Exact endgame card limit must be 12, 14, or 16")
        self.search = search
        self.engine = search.engine
        self.max_nodes = max_nodes
        self.max_cards = max_cards
        self.collect_ties = collect_ties
        self.attempted = 0
        self.solved = 0

    def run(self, state: GameState, *, add_noise: bool = False) -> tuple[list[Action], np.ndarray]:
        cards = sum(state.sizes())
        if not state.terminal and cards <= self.max_cards:
            actions = self.engine.get_legal_actions(state)
            if len(actions) == 1:
                return actions, np.ones(1, dtype=np.float32)
            early = cards > MAX_ENDGAME_CARDS
            action_limit = MAX_EARLY_ENDGAME_ACTIONS if early else MAX_ENDGAME_ACTIONS
            if 2 <= len(actions) <= action_limit:
                self.attempted += 1
                try:
                    if early:
                        proof = solve_root_alpha_beta(self.engine, state, max_nodes=EARLY_ENDGAME_NODES)
                        assert proof.action is not None
                        optimal = {proof.action}
                    else:
                        optimal = exact_root_actions(self.engine, state, actions, max_nodes=self.max_nodes,
                                                     collect_ties=self.collect_ties)
                except ExactSearchBudgetExceeded:
                    pass
                else:
                    self.solved += 1
                    policy = np.array([action in optimal for action in actions], dtype=np.float32)
                    return actions, policy / len(optimal)
        return self.search.run(state, add_noise=add_noise)

    def best_move(self, state: GameState) -> Action | None:
        actions, policy = self.run(state)
        return actions[int(np.argmax(policy))] if actions else None

    def summary(self) -> str:
        return (f"Exact endgame: {self.solved}/{self.attempted} certified, "
                f"{self.attempted - self.solved} budget fallbacks")


def configure_endgame_search(
    search: MCTS, args: Namespace, *, collect_ties: bool = False,
) -> MCTS | ExactEndgameSearch:
    if args.exact_endgame is None and args.exact_endgame_cards is None:
        return search
    return ExactEndgameSearch(
        search, args.exact_endgame or DEFAULT_ENDGAME_NODES,
        max_cards=args.exact_endgame_cards or MAX_ENDGAME_CARDS, collect_ties=collect_ties,
    )
