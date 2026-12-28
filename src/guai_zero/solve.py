"""Solve a six-player perfect-information endgame exactly or with PUCT."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from functools import lru_cache
import json
from pathlib import Path

from .game import Action, Card, GameEngine, GameState, Rank, Suit
from .game.card_basics import SUIT_SYMBOLS
from .mcts import MCTS
from .mcts.search_options import add_hybrid_options, search_evaluator, validate_hybrid_options

SUITS = {symbol: suit for suit, symbol in SUIT_SYMBOLS.items()}
SUITS.update(zip("SHDC", Suit))


@dataclass(frozen=True, slots=True)
class Solution:
    final_state: GameState
    line: tuple[tuple[int, Action], ...]
    visited: int | None = None


def parse_card(name: str) -> Card:
    name = name.strip().upper()
    if name in ("SJ", "BJ"):
        return Card(Rank(name))
    if not name or name[0] not in SUITS:
        raise ValueError(f"Expected a suited card or SJ/BJ: {name!r}")
    return Card(Rank(name[1:]), SUITS[name[0]])


def load_endgame(path: Path, engine: GameEngine) -> GameState:
    data = json.loads(path.read_text(encoding="utf-8"))
    hands = [[parse_card(card) for card in data["hands"][str(seat)]] for seat in range(6)]
    last = data.get("last")
    return engine.from_hands(
        hands, data.get("current", 0), finish_order=tuple(data.get("finish_order", ())),
        last_player=last["player"] if last else -1,
        last_action=Action.from_cards([parse_card(card) for card in last["cards"]]) if last else None,
        n_passes=data.get("passes", 0),
    )


def solve_exact(engine: GameEngine, initial: GameState, *, max_nodes: int = 200_000) -> Solution:
    """Memoized team minimax using exact point differences."""
    visited = 0

    @lru_cache(maxsize=None)
    def search(state: GameState) -> tuple[int, Action | None]:
        nonlocal visited
        visited += 1
        if visited > max_nodes:
            raise ValueError(f"Exact search exceeded {max_nodes} positions")
        if state.scores is not None:
            return state.scores[0] - state.scores[1], None
        sign = 1 if state.team() == 0 else -1
        best, selected = -9, None
        for action in engine.get_legal_actions(state):
            margin, _ = search(engine.apply_action(state, action))
            if sign * margin > best:
                best, selected = sign * margin, action
                if best == 8:
                    break
        if selected is None:
            raise ValueError("Nonterminal position has no legal move")
        return sign * best, selected

    state = initial
    line = []
    try:
        while not state.terminal:
            _, action = search(state)
            assert action is not None
            line.append((state.curr_player, action))
            state = engine.apply_action(state, action)
        return Solution(state, tuple(line), visited)
    finally:
        search.cache_clear()


def solve_mcts(search: MCTS, state: GameState) -> Solution:
    line = []
    while not state.terminal:
        action = search.best_move(state)
        assert action is not None
        line.append((state.curr_player, action))
        state = search.engine.apply_action(state, action)
    return Solution(state, tuple(line))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--endgame", type=Path, required=True)
    parser.add_argument("--exact", action="store_true")
    parser.add_argument("--max-nodes", type=int, default=200_000)
    parser.add_argument("--sims", type=int, default=64)
    evaluators = parser.add_mutually_exclusive_group()
    evaluators.add_argument("--checkpoint", type=Path)
    evaluators.add_argument("--rollout", action="store_true")
    add_hybrid_options(parser)
    args = parser.parse_args(argv)
    validate_hybrid_options(parser, args, network=args.checkpoint is not None)
    if args.exact and (args.checkpoint or args.rollout or args.hybrid):
        parser.error("Exact search does not use an evaluator or hybrid scheduling")
    engine = GameEngine()
    state = load_endgame(args.endgame, engine)
    if args.exact:
        result = solve_exact(engine, state, max_nodes=args.max_nodes)
    else:
        def make_network():
            from .network import NetEvaluator, load_checkpoint

            return NetEvaluator(load_checkpoint(args.checkpoint))

        with search_evaluator(parser, args, engine, serial_rollout=args.rollout,
                              make_network=make_network if args.checkpoint else None) as evaluator:
            result = solve_mcts(MCTS(engine, evaluator, n_sims=args.sims), state)
    for seat, action in result.line:
        print(f"{seat}: {' '.join(map(str, action.physical_cards())) if not action.is_pass else 'pass'}")
    print(f"Scores: {result.final_state.scores}, finish order: {result.final_state.finish_order}")
    if result.visited is not None:
        print(f"Exact positions: {result.visited}")


if __name__ == "__main__":
    main()
