from . import card_basics
from .rule import BaseRuleSet
from .game_data_struct import GameState, Action
from .hand_code import hand2compressed_count

import numpy as np
"""被GamePlay或MCTS调用"""
class GameEngine:

    def __init__(self, rules):
        self.rules = rules
        # 每局游戏初始化后生成
        self.player_catalogs: tuple[ActionCatalog, ...] | None = None

    def deal_cards(self, seed: int = 0):
        """根据 Rules 洗牌、发牌。"""
        ...

    def build_player_catalogs(self, hands):
        """为每位玩家生成初始 ActionCatalog。"""
        self.player_catalogs = tuple(
            ActionCatalog.generate(hand, self.rules)
            for hand in hands
        )

    def create_initial_state(self, seed: int = 0) -> GameState:
        """发牌并创建初始 GameState。"""
        hands = self.deal_cards(seed)
        self.build_player_catalogs(hands)
        return self._make_initial_state(hands)

    def get_legal_actions(self, state: GameState):
        """生成当前状态的合法动作。"""
        ...

    def apply_action(
        self,
        state: GameState,
        action: Action,
    ) -> GameState:
        """纯状态转移，不修改原状态。"""
        ...

    def is_terminal(self, state: GameState) -> bool:
        ...

    def get_winner(self, state: GameState):
        ...