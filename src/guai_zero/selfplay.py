"""Generate compact six-player self-play samples from PUCT visit counts."""
from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np

from .game.game_play import GamePlay
from .mcts import MCTS
from .mcts.endgame import ExactEndgameSearch, add_endgame_option
from .mcts.search_options import add_hybrid_options, search_evaluator, validate_hybrid_options
from .training_data import Sample, save_samples


def play_game(
    env: GamePlay, search: MCTS | ExactEndgameSearch, seed: int = 0, *, reveal: bool = True,
    exploratory_plies: int = 12,
) -> list[Sample]:
    rng = np.random.default_rng(seed)
    state = env.reset(seed, leader=seed % 6)
    trajectory = []
    while not state.terminal:
        actions, policy = search.run(state, add_noise=True)
        if len(trajectory) < exploratory_plies:
            probabilities = policy.astype(np.float64)
            index = int(rng.choice(len(actions), p=probabilities / probabilities.sum()))
        else:
            index = int(np.argmax(policy))
        position = state if reveal else replace(env.observe(), history=())
        trajectory.append((position, tuple(actions), policy, state.team()))
        state = env.step(actions[index])
    return [Sample(position, actions, policy, state.value(team))
            for position, actions, policy, team in trajectory]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--games", type=int, default=1)
    parser.add_argument("--sims", type=int, default=16)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--teacher", type=Path, help="Optional perfect-information network checkpoint")
    parser.add_argument("--hidden", action="store_true", help="Store only player-visible model inputs")
    add_endgame_option(parser)
    add_hybrid_options(parser)
    args = parser.parse_args(argv)
    validate_hybrid_options(parser, args, network=args.teacher is not None)
    if args.games < 1:
        parser.error("--games must be positive")

    def make_network():
        from .network import NetEvaluator, load_checkpoint

        model = load_checkpoint(args.teacher)
        if not model.reveal:
            parser.error("--teacher must be a perfect-information checkpoint")
        return NetEvaluator(model)

    env = GamePlay()
    samples = []
    with search_evaluator(parser, args, env.engine, seed=args.seed,
                          make_network=make_network if args.teacher else None) as evaluator:
        search: MCTS | ExactEndgameSearch = MCTS(env.engine, evaluator, n_sims=args.sims, seed=args.seed)
        if args.exact_endgame is not None:
            search = ExactEndgameSearch(search, args.exact_endgame, collect_ties=True)
        for index in range(args.games):
            samples.extend(play_game(env, search, args.seed + index, reveal=not args.hidden))
    save_samples(args.out, samples)
    print(f"{args.games} games, {len(samples)} samples → {args.out}")
    if isinstance(search, ExactEndgameSearch):
        print(search.summary())


if __name__ == "__main__":
    main()
