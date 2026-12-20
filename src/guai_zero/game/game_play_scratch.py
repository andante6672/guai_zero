from . import card_basics
from .rule import BaseRuleSet
from .game_data_struct import GameState, Action
from . import hand_code
from .hand_code import hand2compressed_count

import numpy as np

def deal_cards(n_decks: int, n_piles: int, seed: int = 0, *, 
               pile_sizes: list[int]|None = None, joker_included: bool = True) -> list[card_basics.Hand]:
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
        pile = tuple(deck[start:start + size])
        piles.append(card_basics.Hand(pile, sort=True))
        start += size
    return piles

# ---------- 状态转移 ----------
from dataclasses import replace

def get_num_active_players(active_players: tuple[int, ...]):
    return sum(p != -1 for p in active_players)

def get_num_required_passes(active_players: tuple[int, ...], last_non_pass_player):
    n_active_players = get_num_active_players(active_players)
    return n_active_players if active_players[last_non_pass_player] == -1 else n_active_players -1

# def _player(player: int, active_players: tuple[int, ...]) -> int:
#     n_active_players = get_num_active_players(active_players)
#     next_player 
#     round_finished = state.n_passes >= n_active - 1
#     for offset in range(1, n_players + 1):
#         next_player = (player + offset) % n_players

#         if active_players[next_player] != -1:
#             return next_player

#     raise RuntimeError("No active player remaining")


def apply_action(state: GameState, action: Action, rules) -> GameState:
    """
    Apply an action and return a new GameState.

    Assumptions:
      - rules.action_to_counts(action) returns a bytes HandVector.
      - rules.is_terminal(finished_players, finish_order) determines
        whether the game has ended.
    """

    if state.terminal:
        raise ValueError("Cannot apply action to a terminal state")

    player = state.curr_player
    n_players = len(state.hands)

    # --------------------------------------------------
    # PASS
    # --------------------------------------------------
    if action.combo_type is None:
        if state.curr_combo_type is None:
            raise ValueError("Cannot pass when there is no active combo")

        new_passes = state.n_passes + 1

        # 如果上一个出牌者仍在游戏中，他不需要 Pass。
        # 如果他已经出完手牌，所有剩余玩家都需要 Pass。
        n_active = n_players - len(state.finished_players)

        last_player_active = state.last_player not in state.finished_players

        n_required_passes = n_active - int(last_player_active)

        if new_passes >= n_required_passes:
            # 一轮 Pass 结束，清空桌面牌型。
            # 下一个玩家从上一个出牌者之后开始。
            next_player = next_active_player(
                state.last_player,
                state.finished_players,
                n_players,
            )

            return replace(
                state,
                curr_player=next_player,
                curr_combo_type=None,
                last_combo_key_rank_level=-1,
                last_player=None,
                consecutive_passes=0,
            )

        # 还没有全部 Pass，继续轮转。
        next_player = next_active_player(
            player,
            state.finished_players,
            n_players,
        )

        return replace(
            state,
            curr_player=next_player,
            consecutive_passes=new_passes,
        )

    # --------------------------------------------------
    # PLAY
    # --------------------------------------------------

    # 把 Action 解码成需要扣除的牌数。
    # 具体编码由 Rules 对应的实现决定。
    cards_to_remove = rules.action_to_counts(action)

    hand = state.hands[player]

    if len(hand) != len(cards_to_remove):
        raise ValueError("HandVector size mismatch")

    if any(c > h for h, c in zip(hand, cards_to_remove)):
        raise ValueError("Player does not have enough cards")

    # 创建新的手牌，不修改原来的 bytes。
    new_hand = bytes(
        h - c for h, c in zip(hand, cards_to_remove)
    )

    new_hands = list(state.hands)
    new_hands[player] = new_hand
    new_hands = tuple(new_hands)

    # 更新出完手牌的玩家。
    finished_players = state.finished_players
    finish_order = state.finish_order

    if not any(new_hand):
        finished_players = finished_players | {player}
        finish_order = finish_order + (player,)

    # 判断游戏是否结束。
    terminal = rules.is_terminal(
        finished_players,
        finish_order,
    )

    # 即使玩家刚刚出完牌，也需要跳过他。
    if terminal:
        next_player = player
    else:
        next_player = next_active_player(
            player,
            finished_players,
            n_players,
        )

    return GameState(
        hands=new_hands,
        curr_player=next_player,

        curr_combo_type=action.combo_type,
        last_combo_key_rank_level=action.key_rank_level,
        last_player=player,

        consecutive_passes=0,

        finished_players=finished_players,
        finish_order=finish_order,

        terminal=terminal,
    )


def apply(self, move: np.ndarray, rules: RuleSet) -> "GameState":
    move = np.ascontiguousarray(np.asarray(move, dtype=np.int8))
    if move.shape != (N_RANKS,):
        raise ValueError(f"动作维度应为 {N_RANKS}")
    new = self.clone()
    p = self.cur_player

    # pass
    if int(move.sum()) == 0:
        if new.last is None and not rules.allow_pass_when_leading:
            raise ValueError("领出时不能 pass")
        new.n_passes += 1
        new.history.append((p, move))
        if new.n_passes >= rules.n_players - 1:
            new.last = None
            new.last_move = None
            new.last_player = None
            new.n_passes = 0
        new.cur_player = (p + 1) % rules.n_players
        return new

    hand = new.hands[p]
    if not bool(np.all(move <= hand)):
        raise ValueError("手里没有这些牌")
    combo = parse(move)
    if combo is None:
        raise ValueError("不是合法牌型")
    if new.last is not None and not combo.beats(new.last):
        raise ValueError(f"{combo} 压不住 {new.last}")

    hand -= move
    new.last = combo
    new.last_move = move
    new.last_player = p
    new.n_passes = 0
    new.history.append((p, move))

    if hand_size(hand) == 0:
        new.terminal = True
        new.winner = p
    new.cur_player = (p + 1) % rules.n_players
    return new


class GamePlay:
    def __init__(self, rule):
        self.rule: BaseRuleSet = rule
        self.hand2vector = hand2compressed_count
        self.cur_state: state.GameState | None = None
        self.initial_hands: list[card_basics.Hand] | None = None

    def reset(self):
        self.initial_hands = deal_cards(**self.rule.get_deal_params())

        return self.cur_state

    # def step(self, action):
    #     self.cur_state = apply_action(
    #         self.cur_state,
    #         action,
    #         self.rules,
    #     )
    #     return self.cur_state

    # def get_legal_actions(self):
    #     return get_legal_actions(
    #         self.cur_state,
    #         self.rules,
    #     )

    # def run_episode(self, action_selector):
    #     self.reset()

    #     while not self.cur_state.is_terminal:
    #         actions = self.get_legal_actions()
    #         action = action_selector(self.cur_state, actions)
    #         self.step(action)

        return self.cur_state.result

# class SuitlessDGLZGamePlay:
#     def __init__(self):
#         self.rules = rule.SuitlessDGLZRule()
#         self.terminal = False

#     def deal(self, seed: int = 0) -> list[list[card_basics.Card]]:
#         return deal_cards(
#             n_decks=self.rules.n_decks,
#             n_piles=self.rules.n_players,
#             seed=seed
#         )

#     def reset(self):
#         self.terminal = False

#     def run_episode(self, ):
#         self.reset()
#         while not self.terminal:
#             legal_actions = self.get_legal_actions()
#             action_star = some_action_selector(legal_actions)
#             self.apply(action_star)
