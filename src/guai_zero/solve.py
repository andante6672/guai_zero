"""Solve a six-player perfect-information endgame exactly or with PUCT."""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import json
from pathlib import Path
from typing import TYPE_CHECKING

from guai_zero.endgame.exact import Solution, solve_exact
from .game import Action, Card, GameEngine, GameState, Rank, Suit
from .game.card_basics import SUIT_SYMBOLS
from .mcts import MCTS
from .mcts.endgame import ExactEndgameSearch, add_endgame_option, configure_endgame_search
from .mcts.search_options import add_hybrid_options, search_evaluator, validate_hybrid_options

if TYPE_CHECKING:
    from guai_zero.endgame.tablebase import Tablebase

SUITS = {symbol: suit for suit, symbol in SUIT_SYMBOLS.items()}
SUITS.update(zip("SHDC", Suit))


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


def solve_mcts(
    search: MCTS | ExactEndgameSearch, state: GameState, *, table: Tablebase | None = None,
) -> Solution:
    line = []
    while not state.terminal:
        proof = table.lookup(state) if table is not None else None
        action = proof.action if proof is not None else search.best_move(state)
        assert action is not None
        line.append((state.curr_player, action))
        state = search.engine.apply_action(state, action)
    return Solution(state, tuple(line))


def main(argv: list[str] | None = None) -> None:
    from guai_zero.endgame.tablebase import open_tablebase

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--endgame", type=Path, required=True)
    parser.add_argument("--exact", action="store_true")
    parser.add_argument("--tablebase", type=Path, help="Consult a read-only tablebase before search")
    parser.add_argument("--max-nodes", type=int, default=200_000)
    parser.add_argument("--sims", type=int, default=64)
    evaluators = parser.add_mutually_exclusive_group()
    evaluators.add_argument("--checkpoint", type=Path)
    evaluators.add_argument("--rollout", action="store_true")
    add_endgame_option(parser)
    add_hybrid_options(parser)
    args = parser.parse_args(argv)
    validate_hybrid_options(parser, args, network=args.checkpoint is not None)
    if args.exact and (args.checkpoint or args.rollout or args.hybrid or args.tablebase
                       or args.exact_endgame is not None or args.exact_endgame_cards is not None):
        parser.error("Exact search cannot be combined with MCTS options such as "
                     "--tablebase, --exact-endgame or --exact-endgame-cards")
    engine = GameEngine()
    state = load_endgame(args.endgame, engine)
    search: MCTS | ExactEndgameSearch | None = None
    if args.exact:
        result = solve_exact(engine, state, max_nodes=args.max_nodes)
    else:
        def make_network():
            from .network import NetEvaluator, load_checkpoint

            return NetEvaluator(load_checkpoint(args.checkpoint))

        with (
            search_evaluator(parser, args, engine, serial_rollout=args.rollout,
                             make_network=make_network if args.checkpoint else None) as evaluator,
            open_tablebase(args.tablebase) if args.tablebase else nullcontext() as table,
        ):
            search = configure_endgame_search(MCTS(engine, evaluator, n_sims=args.sims), args)
            if table is not None and not state.terminal:
                proof = table.lookup(state)
                print(f"Tablebase root: team 0 margin {proof.margin:+d}" if proof else "Tablebase root: unknown")
            result = solve_mcts(search, state, table=table)
    for seat, action in result.line:
        print(f"{seat}: {' '.join(map(str, action.physical_cards())) if not action.is_pass else 'pass'}")
    print(f"Scores: {result.final_state.scores}, finish order: {result.final_state.finish_order}")
    if result.visited is not None:
        print(f"Exact positions: {result.visited}")
    if isinstance(search, ExactEndgameSearch):
        print(search.summary())


if __name__ == "__main__":
    main()
