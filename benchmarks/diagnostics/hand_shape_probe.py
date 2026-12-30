"""Compare the acting player's remaining hand on paired pre-head responses."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from guai_zero.game import GamePlay
from guai_zero.game.hand_code import patch_to_dense, rank_counts, subtract, SUIT_COUNTS
from guai_zero.game.rule import STRAIGHT_WINDOWS
from benchmarks.diagnostics import response_probe as arena
from benchmarks.diagnostics.first_choice import first_choice, difference

FEATURES = ("pairs", "triples", "flushes", "jokers", "singles")


def natural_flushes(hand):
    """Distinct suit/window combinations, independent of duplicate deck copies."""
    return {(s, i) for s in range(4) for i, window in enumerate(STRAIGHT_WINDOWS)
            if all(SUIT_COUNTS[hand[r]][s] for r in window)}


def costs(hand, action, windows=None):
    before = rank_counts(hand)
    remaining = subtract(hand, action.cards)
    after = rank_counts(remaining)
    split = [n for n, m in zip(before[:-2], after[:-2]) if 0 < m < n]
    if windows is None:
        windows = natural_flushes(hand)
    lost = {(s, i) for s, i in windows
            if not all(SUIT_COUNTS[remaining[r]][s] for r in STRAIGHT_WINDOWS[i])}
    if lost:
        lost -= natural_flushes(patch_to_dense(action.cards))
    return dict(pairs=split.count(2), triples=split.count(3), flushes=len(lost),
                jokers=sum(before[-2:]) - sum(after[-2:]), singles=after[:-2].count(1))


def describe(env, row):
    moves = {m.cards.hex(): m for m in env.get_legal_actions()}
    a, b = moves[row["old"]], moves[row["new"]]
    if a.is_pass or b.is_pass:
        return None
    hand = env.observe().hand
    return dict(same_type=a.combo_type == b.combo_type, a=costs(hand, a), b=costs(hand, b),
                types=[a.combo_type.name, b.combo_type.name], ranks=[a.key_rank_level, b.key_rank_level])


def replay(item):
    seed, deal, side, expected = item
    env = GamePlay()
    env.engine = arena.ArenaEngine()
    env.reset(deal, deal % 6)
    nets = arena.policies[seed]
    row = dict(seed=seed, deal=deal, side=side, **first_choice(env, nets["a"], nets["b"], side))
    if expected is not None and row != expected:
        raise ValueError(f"Archive mismatch for {seed}, {deal}, {side}")
    if row["context"] == "opponent" and row["before_head"]:
        row["shape"] = describe(env, row)
    env.engine.moves.cache_clear()
    return row


def estimate(deals, values):
    """Draw whole deals, with each qualifying decision weighted equally."""
    if not deals:
        return dict(n=0, deals=0)
    unique, index = np.unique(deals, return_inverse=True)
    counts = np.bincount(index)
    totals = np.bincount(index, weights=values)
    draws = np.random.default_rng(907).integers(len(unique), size=(10000, len(unique)))
    draws_mean = totals[draws].sum(1) / counts[draws].sum(1)
    lo, hi = np.percentile(draws_mean, (2.5, 97.5))
    return dict(n=len(deals), deals=len(unique), margin=[float(np.mean(values)), float(lo), float(hi)])


def compare(rows, feature):
    # Positive means the lower-cost action scored better, whichever policy preferred it.
    deals, old, new, heads = [], [], [], []
    lower_b = 0
    for r in rows:
        s = r["shape"]
        a, b = s["a"][feature], s["b"][feature]
        if a == b:
            continue
        lower_b += b < a
        sign = 1 if b < a else -1
        ha, ma = difference(r, "aa", "ba")
        hb, mb = difference(r, "ab", "bb")
        deals.append(r["deal"])
        old.append(sign * ma)
        new.append(sign * mb)
        heads.append(sign * (ha + hb) / 2)
    result = estimate(deals, [(a+b)/2 for a, b in zip(old, new)])
    if deals:
        result.update(lower_b=lower_b, old=float(np.mean(old)), new=float(np.mean(new)),
                      head=float(np.mean(heads)))
    return result


def summarize(rows):
    paired = [r for r in rows if r.get("shape")]
    result = dict(total=len(rows), paired=len(paired),
                  passes=sum("shape" in r and r["shape"] is None for r in rows))
    for key, subset in (("all", paired), ("same", [r for r in paired if r["shape"]["same_type"]]),
                        ("cross", [r for r in paired if not r["shape"]["same_type"]])):
        result[key] = dict(n=len(subset), **{f: compare(subset, f) for f in FEATURES})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for path in ("parent", "confirm-parent", "candidates", "archive", "out"):
        parser.add_argument("--" + path, type=Path, required=True)
    parser.add_argument("--start", type=int, required=True)
    args = parser.parse_args()
    archived = [r for group in ("main", "confirm")
                for r in json.loads((args.archive / group / "games.json").read_text())]
    validation = range(args.start, args.start + 192)
    if args.start < 0 or any(r["deal"] in validation for r in archived):
        parser.error("Use nonnegative deals disjoint from the archive")
    tasks = [(r["seed"], r["deal"], r["side"], r) for r in archived
             if r["context"] == "opponent" and r["before_head"]]
    fresh = [(seed, deal, side, None) for deal in validation for seed in arena.SEEDS for side in (0, 1)]
    args.out.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(4, mp_context=get_context("spawn"), initializer=arena.init_worker,
                             initargs=(args,)) as pool:
        for label, jobs in (("archive", tasks), ("fresh", fresh)):
            rows = list(pool.map(replay, jobs))
            report = summarize(rows)
            (args.out / f"{label}-games.json").write_text(json.dumps(rows) + "\n")
            (args.out / f"{label}-metrics.json").write_text(json.dumps(report, indent=2) + "\n")
            print(label, report["all"], flush=True)


if __name__ == "__main__":
    main()
