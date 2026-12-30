"""Build a persistent, partial tablebase for six-seat perfect-information roots."""
from __future__ import annotations

import argparse
from contextlib import closing, contextmanager
from pathlib import Path
from random import Random
import sqlite3
from typing import Iterator

from guai_zero.endgame.exact import ExactSearchBudgetExceeded, RootProof, solve_root_alpha_beta
from guai_zero.game import Action, ComboType, GameEngine, GameState, PASS
from guai_zero.game.rule import DEFAULT_RULES
from guai_zero.mcts.endgame import DEFAULT_ENDGAME_NODES, EARLY_ENDGAME_NODES, MAX_ENDGAME_CARDS

# Bump on any change to rules, score convention, rank/suit or combination encoding.
VERSION = 1
_COMBOS = (None, *ComboType)


def state_key(state: GameState) -> bytes:
    """Six fixed-width hands, six active markers, table summary, then finish order."""
    if state.terminal or state.scores is not None:
        raise ValueError("Only nonterminal decisions belong in the tablebase")
    return (b"".join(state.hands) + bytes(seat + 1 for seat in state.active_players)
            + bytes((state.curr_player, state.last_non_pass_player + 1,
                     _COMBOS.index(state.last_combo_type), state.last_key_rank_level + 1,
                     state.n_passes, *state.finish_order)))


class Tablebase:
    def __init__(self, db: sqlite3.Connection):
        self.db = db

    def lookup(self, state: GameState) -> RootProof | None:
        """A miss or an exhausted budget provides no value or move."""
        row = self.db.execute(
            "SELECT margin, cards, nodes FROM roots WHERE position = ?", (state_key(state),)
        ).fetchone()
        if row is None or row[0] is None:
            return None
        margin, cards, nodes = row
        if not cards:
            return RootProof(margin, PASS, nodes)
        summary = DEFAULT_RULES.classify(cards)
        if summary is None:
            raise ValueError("Invalid stored action")
        return RootProof(margin, Action(*summary, cards), nodes)

    def certify(self, state: GameState, *, max_nodes: int) -> RootProof | None:
        """Reuse exact proofs. Retry unknown roots without saving alpha-beta bounds."""
        known = self.lookup(state)
        if known is not None:
            return known
        try:
            proof = solve_root_alpha_beta(GameEngine(), state, max_nodes=max_nodes)
        except ExactSearchBudgetExceeded:
            self.db.execute("INSERT OR IGNORE INTO roots VALUES (?, NULL, NULL, ?)",
                            (state_key(state), max_nodes))
            return None
        assert proof.action is not None
        self.db.execute("INSERT OR REPLACE INTO roots VALUES (?, ?, ?, ?)",
                        (state_key(state), proof.margin, proof.action.cards, proof.visited))
        return proof


@contextmanager
def open_tablebase(path: Path, *, build: bool = False) -> Iterator[Tablebase]:
    """Read-only unless building. Commit a build only after successful completion."""
    mode = "rwc" if build else "ro"
    with closing(sqlite3.connect(f"{path.resolve().as_uri()}?mode={mode}", uri=True)) as db, db:
        version = db.execute("PRAGMA user_version").fetchone()[0]
        tables = db.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        if build and not tables and version == 0:
            db.execute("BEGIN")
            db.execute("""CREATE TABLE roots (
                position BLOB PRIMARY KEY, margin INTEGER, cards BLOB, nodes INTEGER NOT NULL,
                CHECK (margin IN (-8,-5,-3,-1,0,1,3,5,8)),
                CHECK ((margin IS NULL) = (cards IS NULL))
            ) WITHOUT ROWID""")
            db.execute(f"PRAGMA user_version={VERSION}")
        elif version != VERSION or tables != [("roots",)]:
            raise ValueError("Unsupported tablebase or rule version")
        yield Tablebase(db)


def sample_roots(seed: int, games: int) -> Iterator[GameState]:
    """Generate reproducible decisions from legal random games, without a network."""
    engine = GameEngine()
    for deal in range(seed, seed + games):
        rng = Random(deal)
        state = engine.create_initial_state(deal, leader=deal % 6)
        while not state.terminal:
            actions = engine.get_legal_actions(state)
            if len(actions) > 1 and sum(state.sizes()) <= 14:
                yield state
            state = engine.apply_action(state, rng.choice(actions))


def main(argv: list[str] | None = None) -> None:
    from guai_zero.solve import load_endgame

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", required=True, type=Path)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--endgame", nargs="+", type=Path)
    source.add_argument("--games", type=int, help="Collect decisions with at most 14 cards remaining")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-nodes", type=int, help="Override the 6000/9000 node budgets")
    args = parser.parse_args(argv)
    if args.games is not None and args.games < 1 or args.max_nodes is not None and args.max_nodes < 1:
        parser.error("Games and node budgets must be positive")
    engine = GameEngine()
    roots = ((load_endgame(path, engine) for path in args.endgame) if args.endgame
             else sample_roots(args.seed, args.games))
    total = solved = 0
    with open_tablebase(args.db, build=True) as table:
        for state in roots:
            budget = DEFAULT_ENDGAME_NODES if sum(state.sizes()) <= MAX_ENDGAME_CARDS else EARLY_ENDGAME_NODES
            proof = table.certify(state, max_nodes=args.max_nodes or budget)
            solved += proof is not None
            total += 1
    print(f"Certified: {solved}/{total}, unknown: {total - solved}")


if __name__ == "__main__":
    main()
