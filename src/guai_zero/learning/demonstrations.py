"""Generate whole-deal H1 demonstrations from the acting seat's observation."""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from functools import partial
from multiprocessing import get_context
from pathlib import Path
import argparse
import json

import numpy as np

from guai_zero.game import GamePlay
from guai_zero.strategy.heuristic import choose
from guai_zero.training_data import Sample, save_samples


def demonstrate(deal: int, *, student=None, side=None):
    """Label with H1 even when a student drives one team through the game."""
    if student is not None and side not in (0, 1):
        raise ValueError("Expected a student side")
    env = GamePlay()
    rows = []
    executed = []

    def select(obs, moves):
        if len(moves) == 1:
            return moves[0]
        position = replace(obs, history=())
        teacher = choose(position, moves)
        if side is not None and obs.player % 2 != side:
            return teacher
        action = teacher if student is None else student(position, moves)
        policy = np.zeros(len(moves), dtype=np.float32)
        policy[moves.index(teacher)] = 1
        executed.append(moves.index(action))
        rows.append((position, tuple(moves), policy))
        return action

    scores = env.run_episode(select, deal, deal % 6)
    samples = [Sample(obs, moves, policy, env.cur_state.value(obs.player % 2))
               for obs, moves, policy in rows]
    info = dict(deal=deal, leader=deal % 6, turns=len(env.history), scores=scores,
                choices=len(samples), candidates=sum(len(s.actions) for s in samples))
    if side is not None:
        info.update(side=side, executed=executed)
    return samples, info


def _write(deal, out):
    samples, info = demonstrate(deal)
    save_samples(out / f"{deal}.pkl", samples)
    return info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--start", type=int, required=True)
    parser.add_argument("--train", type=int, default=192)
    parser.add_argument("--validation", type=int, default=48)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if min(args.train, args.validation, args.workers) < 1:
        parser.error("Use positive deal counts and worker count")
    args.out.mkdir(parents=True, exist_ok=False)
    manifest = {}
    start = args.start
    with ProcessPoolExecutor(args.workers, mp_context=get_context("spawn")) as pool:
        for split, count in (("train", args.train), ("validation", args.validation)):
            records = list(pool.map(partial(_write, out=args.out), range(start, start + count)))
            manifest[split] = records
            print(split, count, sum(r["choices"] for r in records), flush=True)
            start += count
    (args.out / "deals.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
