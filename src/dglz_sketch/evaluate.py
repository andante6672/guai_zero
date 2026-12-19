"""评测：残局求解 + 随机发牌对战。不装 torch 也能跑（只是不能用 --net）。"""

from __future__ import annotations

import argparse
import json
from typing import Callable, Optional, Sequence

import numpy as np

from .cards import counts_from_names, pretty
from .combos import parse
from .env import DGLZEnv
from .mcts import MCTS
from .policy import Evaluator, RandomRolloutEvaluator, UniformEvaluator
from .rules import DEFAULT_RULES, RuleSet
from .state import GameState

Agent = Callable[[GameState], np.ndarray]


# ---------------- 残局文件 ----------------
def load_endgame(path: str, rules: RuleSet = DEFAULT_RULES) -> tuple[GameState, dict]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    env = DGLZEnv(rules)
    hands = np.zeros((rules.n_players, 15), dtype=np.int8)
    for p_str, names in data["hands"].items():
        hands[int(p_str)] = counts_from_names(names)

    state = GameState(hands=hands, current=int(data.get("current", 0)))
    last = data.get("last")
    if last:
        move = counts_from_names(last["cards"])
        state.last_move = move
        state.last = parse(move)
        if state.last is None:
            raise ValueError(f"残局里的 last 不是合法牌型: {last}")
        state.last_player = int(last.get("player", 0))
    return state, data


# ---------------- 各种 agent ----------------
def random_agent(rng: np.random.Generator, rules: RuleSet) -> Agent:
    def act(state: GameState) -> np.ndarray:
        moves = state.legal_moves(rules)
        return moves[int(rng.integers(len(moves)))]
    return act


def mcts_agent(mcts: MCTS, rules: RuleSet) -> Agent:
    def act(state: GameState) -> np.ndarray:
        move, _ = mcts.best_move(state)
        return move
    return act


# ---------------- 对战 ----------------
def play_match(games: int = 50, sims: int = 20, seed: int = 0,
               evaluator: Optional[Evaluator] = None, rules: RuleSet = DEFAULT_RULES) -> dict:
    env = DGLZEnv(rules, seed=seed)
    rng = np.random.default_rng(seed)
    ev = evaluator or UniformEvaluator(rules)

    wins = {0: 0, 1: 0}
    plies_total = 0
    for g in range(games):
        mcts = MCTS(ev, rules, n_sims=sims, seed=seed + g)
        agents = {0: mcts_agent(mcts, rules), 1: random_agent(rng, rules),
                  2: mcts_agent(mcts, rules), 3: random_agent(rng, rules)}
        state = env.reset()
        plies = 0
        while not state.is_terminal():
            mv = agents[state.current](state)
            state = state.apply(mv, rules)
            plies += 1
            env.check(state)
        wins[state.winner % 2] += 1
        plies_total += plies

    return {
        "games": games,
        "team0_winrate": wins[0] / games,
        "team1_winrate": wins[1] / games,
        "avg_plies": plies_total / games,
    }


# ---------------- 残局求解 ----------------
def solve_endgame(path: str, sims: int = 200, evaluator: str = "rollout",
                  net_path: Optional[str] = None, rules: RuleSet = DEFAULT_RULES,
                  verbose: bool = True) -> tuple[GameState, list]:
    state, meta = load_endgame(path, rules)
    ev: Evaluator
    if evaluator == "net":
        if not net_path:
            raise ValueError("evaluator=net 时必须给 net_path")
        from .network import NetEvaluator, load_checkpoint   # 延迟导入，没装 torch 也能用其余功能

        ev = NetEvaluator(load_checkpoint(net_path), rules)
    elif evaluator == "rollout":
        ev = RandomRolloutEvaluator(rules)
    elif evaluator == "uniform":
        ev = UniformEvaluator(rules)
    else:
        raise ValueError(f"未知 evaluator: {evaluator}")

    mcts = MCTS(ev, rules, n_sims=sims)
    if verbose:
        print(f"残局：{meta.get('name', path)}")
        for p in range(rules.n_players):
            print(f"  玩家{p}（{p}）: {pretty(state.hands[p])}")
        if state.last is not None:
            print(f"  需要压：{state.last}（玩家{state.last_player} 打出）")
        print("-" * 60)

    line = []
    s = state
    for _ in range(60):
        if s.is_terminal():
            break
        moves, pi = mcts.run(s, add_noise=False)
        if not moves:
            break
        order = np.argsort(-pi)[:3]
        idx = int(order[0])
        mv = moves[idx]
        line.append((s.current, mv.copy()))
        if verbose:
            alts = "，".join(f"{pretty(moves[i]) or 'pass'} {pi[i]:.2f}" for i in order)
            print(f"玩家{s.current}: {pretty(mv) or 'pass':<12s} | 候选 {alts}")
        s = s.apply(mv, rules)

    if verbose:
        print("-" * 60)
        if s.winner is not None:
            print(f"结果：玩家{s.winner} 走完，{s.winner % 2} 队胜（共 {len(line)} 手）")
        else:
            print("结果：达到步数上限，未分胜负")
    return s, line


def main(argv: Optional[list[str]] = None) -> None:
    ap = argparse.ArgumentParser(description="大怪路子评测")
    ap.add_argument("--endgame", type=str, default=None, help="明牌残局 json；给了就只解这一局")
    ap.add_argument("--sims", type=int, default=200)
    ap.add_argument("--evaluator", choices=["rollout", "uniform", "net"], default="rollout")
    ap.add_argument("--net", type=str, default=None)
    ap.add_argument("--games", type=int, default=50)
    args = ap.parse_args(argv)

    if args.endgame:
        solve_endgame(args.endgame, args.sims, args.evaluator, args.net)
        return

    ev: Evaluator
    if args.net or args.evaluator == "net":
        if not args.net:
            raise ValueError("evaluator=net 时必须给 --net")
        from .network import NetEvaluator, load_checkpoint

        ev = NetEvaluator(load_checkpoint(args.net))
    elif args.evaluator == "rollout":
        ev = RandomRolloutEvaluator()
    else:
        ev = UniformEvaluator()

    res = play_match(args.games, args.sims, evaluator=ev)
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()