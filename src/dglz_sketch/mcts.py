"""PUCT 搜索。

四人两队是交替入座（0/1/2/3 队色交替），所以"下一层永远是对手"成立，
备份时逐层取负即可。改成三人桌或换座位时，这段必须重写。

价值一律记成"该节点行动者视角"，父节点选子节点时取 -Q。
"""

from __future__ import annotations

import math
from typing import Optional, Sequence

import numpy as np

from .encode import moves_matrix
from .policy import Evaluator, UniformEvaluator
from .rules import DEFAULT_RULES, RuleSet
from .state import GameState


class Node:
    __slots__ = ("state", "prior", "N", "W", "children", "moves", "terminal", "value")

    def __init__(self, state: GameState, prior: float = 1.0):
        self.state = state
        self.prior = prior
        self.N = 0
        self.W = 0.0
        self.children: Optional[list["Node"]] = None
        self.moves: Optional[list[np.ndarray]] = None
        self.terminal = state.is_terminal()
        self.value = state.value_for_current() if self.terminal else 0.0


class MCTS:
    def __init__(
        self,
        evaluator: Optional[Evaluator] = None,
        rules: RuleSet = DEFAULT_RULES,
        n_sims: int = 100,
        c_puct: float = 1.5,
        dirichlet_alpha: float = 0.3,
        dirichlet_frac: float = 0.25,
        seed: int = 0,
    ):
        self.evaluator: Evaluator = evaluator or UniformEvaluator(rules)
        self.rules = rules
        self.n_sims = n_sims
        self.c_puct = c_puct
        self.dirichlet_alpha = dirichlet_alpha
        self.dirichlet_frac = dirichlet_frac
        self.rng = np.random.default_rng(seed)

    # ---------- 扩展 ----------
    def _expand(self, node: Node) -> float:
        moves = node.state.legal_moves(self.rules)
        if not moves:
            node.children = []
            node.moves = []
            return node.state.value_for_current()

        priors, value = self.evaluator(node.state, moves)
        priors = np.asarray(priors, dtype=np.float64)
        priors = np.clip(priors, 1e-8, None)
        priors /= priors.sum()

        node.moves = list(moves)
        node.children = [Node(node.state.apply(m, self.rules), float(p)) for m, p in zip(moves, priors)]
        return float(value)

    # ---------- 选择 ----------
    def _select_child(self, node: Node) -> Node:
        sqrt_n = math.sqrt(max(node.N, 1))
        best, best_score = None, -float("inf")
        for child in node.children:
            q = -child.W / child.N if child.N > 0 else 0.0          # 父视角
            u = self.c_puct * child.prior * sqrt_n / (1 + child.N)
            score = q + u
            if score > best_score:
                best_score, best = score, child
        return best

    # ---------- 一次模拟 ----------
    def _simulate(self, root: Node) -> None:
        node = root
        path = [node]
        while node.children is not None and not node.terminal:
            node = self._select_child(node)
            path.append(node)
            if node.terminal:
                break

        if node.terminal:
            value = node.value
        else:
            value = self._expand(node)

        for n in reversed(path):
            n.N += 1
            n.W += value
            value = -value

    # ---------- 对外接口 ----------
    def run(self, state: GameState, add_noise: bool = True):
        """返回 (moves, pi)，pi 是根节点访问次数分布。"""
        # Initialization
        root = Node(state)
        if root.terminal:
            return [], np.zeros(0, dtype=np.float32)
        self._expand(root)

        if add_noise and len(root.children) > 1:
            noise = self.rng.dirichlet([self.dirichlet_alpha] * len(root.children))
            for child, eps in zip(root.children, noise):
                child.prior = (1 - self.dirichlet_frac) * child.prior + self.dirichlet_frac * float(eps)

        for _ in range(self.n_sims):
            self._simulate(root)

        visits = np.array([c.N for c in root.children], dtype=np.float64)
        if visits.sum() <= 0:
            pi = np.full(len(visits), 1.0 / len(visits))
        else:
            pi = visits / visits.sum()
        return list(root.moves), pi.astype(np.float32)

    def best_move(self, state: GameState):
        moves, pi = self.run(state, add_noise=False)
        if not moves:
            return None, pi
        return moves[int(np.argmax(pi))], pi

    # ---------- 主变例 ----------
    def principal_variation(self, state: GameState, max_plies: int = 12):
        """反复取访问数最高的着法，给出一条应对线。"""
        line = []
        s = state
        for _ in range(max_plies):
            if s.is_terminal():
                break
            move, _ = self.best_move(s)
            if move is None:
                break
            line.append((s.current, move.copy()))
            s = s.apply(move, self.rules)
        return line, s