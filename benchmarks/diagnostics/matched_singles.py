"""Hold type, key rank and both physical joker counts fixed in a response comparison."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from multiprocessing import get_context
from pathlib import Path

from guai_zero.game import GamePlay
from guai_zero.game.hand_code import patch_to_dense, rank_counts, subtract
from benchmarks.diagnostics import response_probe as arena
from benchmarks.diagnostics.first_choice import continuation, context
from benchmarks.diagnostics.hand_shape_probe import compare, describe


def alternatives(hand, chosen, moves):
    if chosen.is_pass:
        return []
    jokers = patch_to_dense(chosen.cards)[-2:]
    singletons = rank_counts(subtract(hand, chosen.cards))[:-2].count(1)
    return [m for m in moves if m != chosen and m.combo_type == chosen.combo_type
            and m.key_rank_level == chosen.key_rank_level
            and patch_to_dense(m.cards)[-2:] == jokers
            and rank_counts(subtract(hand, m.cards))[:-2].count(1) != singletons]


def run(item):
    seed, deal, side = item
    env = GamePlay()
    env.engine = arena.ArenaEngine()
    state = env.reset(deal, deal % 6)
    nets = arena.policies[seed]
    row = dict(seed=seed, deal=deal, side=side)
    while state.head is None:
        obs = env.observe()
        moves = env.get_legal_actions()
        actor = nets["a"] if state.team() == side else arena.rule_choice
        a = moves[0] if len(moves) == 1 else actor(obs, moves)
        if state.team() == side and context(obs) == "opponent" and not a.is_pass:
            other = alternatives(obs.hand, a, moves)
            if other:
                b = actor(obs, other)
                row.update(ply=len(env.history), seat=obs.player, old=a.cards.hex(), new=b.cards.hex(),
                           outcomes={k + name: continuation(env, move, net, side)
                                     for k, move in (("a", a), ("b", b)) for name, net in nets.items()})
                row["shape"] = describe(env, row)
                break
        state = env.step(a)
    env.engine.moves.cache_clear()
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for path in ("parent", "confirm-parent", "candidates", "out"):
        parser.add_argument("--" + path, type=Path, required=True)
    parser.add_argument("--start", type=int, required=True)
    args = parser.parse_args()
    if args.start < 0:
        parser.error("Expected a nonnegative first deal")
    jobs = [(seed, d, s) for d in range(args.start, args.start + 192) for seed in arena.SEEDS for s in (0, 1)]
    with ProcessPoolExecutor(4, mp_context=get_context("spawn"), initializer=arena.init_worker,
                             initargs=(args,)) as pool:
        rows = list(pool.map(run, jobs))
    matched = [r for r in rows if "shape" in r]
    report = dict(total=len(rows), matched=compare(matched, "singles"),
                  by_seed={s: compare([r for r in matched if r["seed"] == s], "singles") for s in arena.SEEDS})
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "games.json").write_text(json.dumps(rows) + "\n")
    (args.out / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report)


if __name__ == "__main__":
    main()
