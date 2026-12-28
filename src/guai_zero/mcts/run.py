"""PUCT with lazy successor construction and a fixed team-0 value perspective."""
from __future__ import annotations

from math import sqrt
from typing import Callable, Protocol, Sequence

import numpy as np

from ..game.action import Action
from ..game.game_engine import GameEngine
from ..game.state import GameState


class Evaluator(Protocol):
    def __call__(self, state: GameState, actions: Sequence[Action]) -> tuple[np.ndarray, float]:
        """Return candidate priors and the value from the current team's perspective."""
        ...


def uniform_evaluator(state: GameState, actions: Sequence[Action]) -> tuple[np.ndarray, float]:
    return np.full(len(actions), 1 / len(actions)), 0.0


def rollout_value(
    engine: GameEngine, state: GameState, rng: np.random.Generator,
    actions: Sequence[Action] | None = None,
) -> float:
    team = state.team()
    choices = engine.get_legal_actions(state) if actions is None else actions
    while not state.terminal:
        state = engine.apply_action(state, choices[int(rng.integers(len(choices)))])
        choices = engine.get_legal_actions(state)
    return state.value(team)


class RolloutEvaluator:
    def __init__(self, engine: GameEngine, seed: int = 0):
        self.engine = engine
        self.rng = np.random.default_rng(seed)

    def __call__(self, state: GameState, actions: Sequence[Action]) -> tuple[np.ndarray, float]:
        priors, _ = uniform_evaluator(state, actions)
        return priors, rollout_value(self.engine, state, self.rng, actions)


class _Node:
    __slots__ = ("state", "actions", "priors", "visits", "totals", "children")

    def __init__(self, state: GameState):
        self.state = state
        self.actions: list[Action] = []
        self.priors = np.empty(0)
        self.visits = np.empty(0, dtype=np.int32)
        self.totals = np.empty(0)
        self.children: dict[int, _Node] = {}


class MCTS:
    def __init__(
        self, engine: GameEngine | None = None, evaluator: Evaluator = uniform_evaluator,
        *, n_sims: int = 100, c_puct: float = 1.5, seed: int = 0,
    ):
        if n_sims < 1 or c_puct < 0:
            raise ValueError("Expected positive simulations and nonnegative exploration")
        self.engine = engine or GameEngine()
        self.evaluator = evaluator
        self.n_sims = n_sims
        self.c_puct = c_puct
        self.rng = np.random.default_rng(seed)

    def _expand(self, node: _Node, evaluator: Evaluator) -> float:
        node.actions = self.engine.get_legal_actions(node.state)
        if not node.actions:
            raise ValueError("A nonterminal position must have a legal action")
        priors, value = evaluator(node.state, node.actions)
        priors = np.asarray(priors, dtype=np.float64)
        if (priors.shape != (len(node.actions),) or not np.isfinite(priors).all()
                or (priors < 0).any() or not -1 <= value <= 1):
            raise ValueError("Evaluator returned invalid priors or value")
        priors = np.maximum(priors, 1e-12)
        node.priors = priors / priors.sum()
        node.visits = np.zeros(len(priors), dtype=np.int32)
        node.totals = np.zeros(len(priors), dtype=np.float64)
        return float(value) if node.state.team() == 0 else -float(value)

    def run(
        self, state: GameState, *, add_noise: bool = False,
        solve_leaf: Callable[[GameState], float | None] | None = None,
    ) -> tuple[list[Action], np.ndarray]:
        """Search the root. An optional leaf solver certifies values in team-0 perspective."""
        if state.terminal:
            return [], np.empty(0, dtype=np.float32)
        root = _Node(state)
        # The root contributes priors only. A hybrid evaluator can skip its value rollouts.
        root_evaluator = self.evaluator
        if hasattr(type(self.evaluator), "evaluate_root"):
            root_evaluator = getattr(self.evaluator, "evaluate_root")
        self._expand(root, root_evaluator)
        if add_noise and len(root.actions) > 1:
            root.priors = 0.75 * root.priors + 0.25 * self.rng.dirichlet(
                np.full(len(root.actions), 0.3))
        proved: dict[_Node, float] = {}
        for _ in range(self.n_sims):
            node = root
            path = []
            while node.actions:
                sign = 1 if node.state.team() == 0 else -1
                visits = node.visits
                q = sign * node.totals / np.maximum(visits, 1)
                u = self.c_puct * node.priors * sqrt(max(int(visits.sum()), 1)) / (1 + visits)
                edge = int(np.argmax(q + u))
                path.append((node, edge))
                child = node.children.get(edge)
                if child is None:
                    child = _Node(self.engine.apply_action(node.state, node.actions[edge]))
                    node.children[edge] = child
                node = child
            if node.state.terminal:
                value = node.state.value(0)
            elif solve_leaf is None:
                value = self._expand(node, self.evaluator)
            else:
                value = proved.get(node)
                if value is None:
                    value = solve_leaf(node.state)
                    if value is None:
                        value = self._expand(node, self.evaluator)
                    else:
                        if not -1 <= value <= 1:
                            raise ValueError("Exact leaf value must be between -1 and 1")
                        proved[node] = value
            for parent, edge in path:
                parent.visits[edge] += 1
                parent.totals[edge] += value
        return root.actions, (root.visits / self.n_sims).astype(np.float32)

    def best_move(self, state: GameState) -> Action | None:
        actions, policy = self.run(state)
        return actions[int(np.argmax(policy))] if actions else None
