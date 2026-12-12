"""评估器（先验 + 价值）。

MCTS 只认一个协议：

    evaluator(state, moves) -> (priors: (K,) 归一化概率, value: float)
    value 从 state.current 的视角给出，赢=+1，输=-1。

这样"均匀先验""随机 rollout""神经网络"三种实现可以互换，
搜索代码永远不用改。
"""

from __future__ import annotations

from typing import Protocol, Sequence

import numpy as np

from .rules import DEFAULT_RULES, RuleSet
from .state import GameState


class Evaluator(Protocol):
    def __call__(self, state: GameState, moves: Sequence[np.ndarray]) -> tuple[np.ndarray, float]: ...


class UniformEvaluator:
    """先验均匀、价值为 0。MCTS 退化成"能一步走完就走完"的搜索器，
    用来验证规则和搜索没写错，也适合当最便宜的基线。"""

    def __init__(self, rules: RuleSet = DEFAULT_RULES):
        self.rules = rules

    def __call__(self, state: GameState, moves: Sequence[np.ndarray]):
        k = len(moves)
        return np.full(k, 1.0 / k, dtype=np.float32), 0.0


class RandomRolloutEvaluator:
    """随机 rollout 估价值。慢，但在小残局上已经能下得像个"会算"的对手。"""

    def __init__(self, rules: RuleSet = DEFAULT_RULES, n_rollouts: int = 4, max_plies: int = 60, seed: int = 0):
        self.rules = rules
        self.n_rollouts = n_rollouts
        self.max_plies = max_plies
        self.rng = np.random.default_rng(seed)

    def _rollout(self, state: GameState) -> float:
        s = state
        me = state.current
        for _ in range(self.max_plies):
            if s.is_terminal():
                break
            moves = s.legal_moves(self.rules)
            if not moves:
                break
            s = s.apply(moves[int(self.rng.integers(len(moves)))], self.rules)
        if not s.is_terminal() or s.winner is None:
            return 0.0
        return 1.0 if (me % 2) == (s.winner % 2) else -1.0

    def __call__(self, state: GameState, moves: Sequence[np.ndarray]):
        value = float(np.mean([self._rollout(state) for _ in range(self.n_rollouts)]))
        k = len(moves)
        return np.full(k, 1.0 / k, dtype=np.float32), value