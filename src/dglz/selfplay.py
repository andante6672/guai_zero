"""自对弈生成训练数据。不依赖 torch，跑完就是一个 pkl。"""

from __future__ import annotations

import argparse
import pickle
from typing import Optional

import numpy as np

from .encode import moves_matrix, state_features
from .env import DGLZEnv
from .mcts import MCTS
from .policy import Evaluator, UniformEvaluator
from .rules import DEFAULT_RULES, RuleSet


def play_game(env: DGLZEnv, mcts: MCTS, rules: RuleSet, temperature: float = 1.0,
              temp_plies: int = 8, seed: int = 0) -> list[dict]:
    rng = np.random.default_rng(seed)
    state = env.reset()
    samples: list[dict] = []
    ply = 0

    while not state.is_terminal():
        moves, pi = mcts.run(state, add_noise=True)
        if not moves:
            break
        if ply < temp_plies and temperature > 0:
            probs = np.power(pi, 1.0 / temperature)
            probs = probs / probs.sum()
            idx = int(rng.choice(len(moves), p=probs))
        else:
            idx = int(np.argmax(pi))

        samples.append(
            {
                "s": state_features(state, reveal=True),
                "a": moves_matrix(moves, rules),
                "pi": pi.astype(np.float32),
                "player": state.current,
                "team": state.current % 2,
            }
        )
        state = state.apply(moves[idx], rules)
        ply += 1

    if state.winner is None:
        return []
    win_team = state.winner % 2
    for rec in samples:
        rec["z"] = np.float32(1.0 if rec["team"] == win_team else -1.0)
    return samples


def main(argv: Optional[list[str]] = None) -> None:
    ap = argparse.ArgumentParser(description="大怪路子自对弈数据生成")
    ap.add_argument("--games", type=int, default=10)
    ap.add_argument("--sims", type=int, default=30)
    ap.add_argument("--out", type=str, default="data/selfplay.pkl")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    rules = DEFAULT_RULES
    env = DGLZEnv(rules, seed=args.seed)
    evaluator: Evaluator = UniformEvaluator(rules)
    mcts = MCTS(evaluator, rules, n_sims=args.sims, seed=args.seed)

    all_samples: list[dict] = []
    for g in range(args.games):
        samples = play_game(env, mcts, rules, seed=args.seed + g)
        all_samples.extend(samples)
        if (g + 1) % max(1, args.games // 5) == 0:
            print(f"[{g + 1}/{args.games}] 累计样本 {len(all_samples)}")

    with open(args.out, "wb") as f:
        pickle.dump(all_samples, f)
    print(f"已保存 {len(all_samples)} 条样本到 {args.out}")


if __name__ == "__main__":
    main()