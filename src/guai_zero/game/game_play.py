from . import card_basics
from . import rules

import numpy as np
"""
通常指一个线性的episode
"""
def deal_cards(n_decks: int, n_piles: int, seed: int = 0, *, 
               pile_sizes: list[int]|None = None, joker_included: bool = True) -> list[list[card_basics.Card]]:
    """发牌函数，返回一个二维列表，表示每个玩家的手牌。"""
    deck = n_decks * list((card_basics.DECK54 if joker_included else card_basics.DECK52))
    rng = np.random.default_rng(seed)
    rng.shuffle(deck)
    if pile_sizes is None:
        pile_size, remainder = divmod(len(deck), n_piles)
        if remainder > 0:
            raise ValueError(f"牌数 {len(deck)} 不能被玩家数 {n_piles} 整除，请指定 pile_sizes")
        pile_sizes = [pile_size] * n_piles

    if len(pile_sizes) != n_piles:
        raise ValueError(f"pile_sizes 长度 {len(pile_sizes)} 与 n_piles {n_piles} 不一致")

    if sum(pile_sizes) != len(deck):
        raise ValueError(f"pile_sizes 总和 {sum(pile_sizes)} 不等于牌堆长度 {len(deck)}")    

    piles = []
    start = 0
    for size in pile_sizes:
        piles.append(deck[start:start + size])
        start += size
    return piles

class GamePlay:
    def __init__(self, rules):
        self.rules = rules
        self.cur_state = None

    def reset(self):
        self.cur_state = self.deal()
        return self.cur_state

    def step(self, action):
        self.cur_state = apply_action(
            self.cur_state,
            action,
            self.rules,
        )
        return self.cur_state

    def get_legal_actions(self):
        return get_legal_actions(
            self.cur_state,
            self.rules,
        )

    def run_episode(self, action_selector):
        self.reset()

        while not self.cur_state.is_terminal:
            actions = self.get_legal_actions()
            action = action_selector(self.cur_state, actions)
            self.step(action)

        return self.cur_state.result

class SuitlessDGLZGamePlay:
    def __init__(self):
        self.rules = rules.SuitlessDGLZRule()
        self.terminal = False

    def deal(self, seed: int = 0) -> list[list[card_basics.Card]]:
        return deal_cards(
            n_decks=self.rules.n_decks,
            n_piles=self.rules.n_players,
            seed=seed
        )

    def reset(self):
        self.terminal = False

    def run_episode(self, ):
        self.reset()
        while not self.terminal:
            legal_actions = self.get_legal_actions()
            action_star = some_action_selector(legal_actions)
            self.apply(action_star)
