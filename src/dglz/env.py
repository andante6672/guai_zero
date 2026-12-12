"""发牌与对局封装。"""

from __future__ import annotations

from typing import Optional

import numpy as np

from .cards import full_deck, hand_size
from .rules import DEFAULT_RULES, RuleSet
from .state import GameState


class DGLZEnv:
    def __init__(self, rules: RuleSet = DEFAULT_RULES, seed: int = 0):
        self.rules = rules
        self.rng = np.random.default_rng(seed)

    # ---------- 发牌 ----------
    def random_deal(self) -> np.ndarray:
        deck = np.array(full_deck(self.rules.n_decks), dtype=np.int8)
        self.rng.shuffle(deck)
        hands = np.zeros((self.rules.n_players, 15), dtype=np.int8)
        size = self.rules.hand_size
        for p in range(self.rules.n_players):
            chunk = deck[p * size : (p + 1) * size]
            for idx in chunk:
                hands[p, idx] += 1
        return hands

    def deal_from_counts(self, counts: list[np.ndarray]) -> np.ndarray:
        hands = np.stack([np.asarray(c, dtype=np.int8) for c in counts])
        if hands.shape != (self.rules.n_players, 15):
            raise ValueError(f"手牌形状应为 ({self.rules.n_players}, 15)")
        return hands

    # ---------- 开局 ----------
    def reset(self, hands: Optional[np.ndarray] = None, current: int = 0,
              last=None, last_move=None, last_player=None) -> GameState:
        if hands is None:
            hands = self.random_deal()
        state = GameState(hands=hands.copy(), current=current)
        if last is not None:
            state.last = last
            state.last_move = None if last_move is None else last_move.copy()
            state.last_player = last_player
        return state

    # ---------- 一致性检查（调试用） ----------
    def check(self, state: GameState) -> None:
        total = int(state.hands.sum())
        for p in range(self.rules.n_players):
            assert state.hands[p].min() >= 0, f"玩家 {p} 手牌出现负数，int8 回绕了"
        assert total > 0 or state.done, "牌打完了却没有终局"
        if state.done:
            assert state.winner is not None
            assert hand_size(state.hands[state.winner]) == 0