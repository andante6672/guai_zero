"""Record a deterministic game and cross-check the generator against the engine."""
from collections import Counter
from itertools import combinations
from random import Random

from ..game import Action, GamePlay, PASS
from ..game.card_basics import DECK54, Rank
from ..game.hand_code import decompress_hand
from ..game.rule import COMBO_SIZE
from ..strategy.heuristic import choose

NAMES = dict(single="单张", pair="对子", triple="三张", straight="顺子", flush="同花",
             triple_pair="三带二", quad_one="四带一", straight_flush="同花顺", quint="五同")


def describe(move):
    if move.is_pass:
        return ["过牌", "", []]
    return [NAMES[move.combo_type.value], list(Rank)[move.key_rank_level].value,
            list(map(str, move.physical_cards()))]


def check_moves(env, state, moves, hand):
    unique = set(moves)
    if not moves or len(moves) != len(unique):
        raise ValueError("候选为空或重复")
    if (PASS in unique) != (state.last_combo_type is not None):
        raise ValueError("过牌选项与桌面不符")
    for move in moves:
        try:
            env.engine.apply_action(state, move)
        except ValueError as exc:
            raise ValueError(f"候选无法执行 {describe(move)}") from exc
    if len(hand) > 10:
        return False
    # Exhaust physical subsets without using the rank/suit candidate scaffold.
    expected = {PASS} if state.last_combo_type is not None else set()
    for n in set(COMBO_SIZE.values()):
        for cards in combinations(hand, n):
            try:
                move = Action.from_cards(cards)
            except ValueError:
                continue
            if env.rules.beats(move.combo_type, move.key_rank_level,
                               state.last_combo_type, state.last_key_rank_level):
                expected.add(move)
    if expected != unique:
        raise ValueError(f"枚举差异，缺少 {expected - unique}，多出 {unique - expected}")
    return True


def record(seed=17, leader=0, policy="h1", *, evaluator=None, model_team=0):
    env = GamePlay()
    state = env.reset(seed, leader)
    rng = Random(seed)
    steps = []
    table = None
    played = Counter()
    deck = Counter(DECK54 * 3)
    while not state.terminal:
        seat = state.curr_player
        hands = [decompress_hand(h) for h in state.hands]
        moves = env.get_legal_actions()
        try:
            exhaustive = check_moves(env, state, moves, hands[seat])
            probabilities = None
            if evaluator is not None and seat % 2 == model_team:
                weights, _ = evaluator(env.observe(), moves)
                probabilities = list(map(float, weights))
                if len(probabilities) != len(moves):
                    raise ValueError("策略输出与候选数量不符")
                move = moves[max(range(len(moves)), key=probabilities.__getitem__)]
            elif policy == "random":
                move = rng.choice(moves)
            else:
                move = choose(env.observe(), moves, team_play=policy == "h2")
            index = moves.index(move)
            after = env.step(move)
            rest = decompress_hand(after.hands[seat])
            played.update(move.physical_cards())
            if Counter(rest) + Counter(move.physical_cards()) != Counter(hands[seat]):
                raise ValueError("行动者扣牌不符")
            if any(state.hands[i] != after.hands[i] for i in range(6) if i != seat):
                raise ValueError("非行动座位手牌变化")
            if played + Counter(c for h in after.hands for c in decompress_hand(h)) != deck:
                raise ValueError("三副牌总量不守恒")
        except ValueError as exc:
            raise ValueError(f"seed={seed} 第 {len(steps)+1} 步 座位 {seat} {exc}") from exc
        steps.append(dict(seat=seat, probabilities=probabilities, hands=[list(map(str, h)) for h in hands],
                          table=table, passes=state.n_passes, moves=list(map(describe, moves)),
                          index=index, rest=list(map(str, rest)), next=after.curr_player,
                          cleared=after.last_combo_type is None, order=after.finish_order,
                          exhaustive=exhaustive))
        if not move.is_pass:
            table = [seat, describe(move)]
        if after.last_combo_type is None:
            table = None
        state = after
    return dict(seed=seed, leader=leader, policy=policy, steps=steps, scores=state.scores)
