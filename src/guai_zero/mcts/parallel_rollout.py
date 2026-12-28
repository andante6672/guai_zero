"""Process workers for independent rollout batches at a PUCT leaf."""
from __future__ import annotations

from concurrent.futures import Executor, ProcessPoolExecutor
from contextlib import contextmanager
from multiprocessing import get_context
from random import Random
from typing import Sequence

import numpy as np

from ..game import Action, GameEngine, GameState
from .cpu_affinity import pin_process
from .run import Evaluator, rollout_value

_worker_engine: GameEngine | None = None
_worker_setup_error: str | None = None


def _init_worker(engine: GameEngine, cpus: frozenset[int] | None) -> None:
    global _worker_engine, _worker_setup_error
    _worker_engine = engine
    _worker_setup_error = None
    if cpus is not None:
        try:
            pin_process(cpus)
        except (OSError, AttributeError) as exc:
            _worker_setup_error = str(exc)


def _check_worker() -> None:
    if _worker_setup_error is not None:
        raise OSError(f"Cannot bind rollout worker: {_worker_setup_error}")


def _run_batch(state: GameState, seeds: tuple[int, ...]) -> float:
    _check_worker()
    assert _worker_engine is not None
    return sum(rollout_value(_worker_engine, state, np.random.default_rng(seed)) for seed in seeds)


class ParallelRolloutEvaluator:
    def __init__(
        self, pool: Executor, base: Evaluator, *, workers: int, samples: int, weight: float, seed: int,
    ):
        self.pool = pool
        self.base = base
        self.jobs = min(samples, workers)
        self.samples = samples
        self.weight = weight
        self.rng = Random(seed)

    def evaluate_root(self, state: GameState, actions: Sequence[Action]) -> tuple[np.ndarray, float]:
        return self.base(state, actions)

    def __call__(self, state: GameState, actions: Sequence[Action]) -> tuple[np.ndarray, float]:
        seeds = tuple(self.rng.getrandbits(64) for _ in range(self.samples))
        batches = [self.pool.submit(_run_batch, state, seeds[index::self.jobs]) for index in range(self.jobs)]
        priors, value = self.base(state, actions)
        rollout = sum(batch.result() for batch in batches) / self.samples
        return priors, (1 - self.weight) * value + self.weight * rollout


@contextmanager
def parallel_rollout(
    engine: GameEngine, cpus: frozenset[int] | None, base: Evaluator, *,
    workers: int, samples: int, weight: float, seed: int,
):
    with ProcessPoolExecutor(max_workers=min(workers, samples), mp_context=get_context("spawn"),
                             initializer=_init_worker, initargs=(engine, cpus)) as pool:
        pool.submit(_check_worker).result()
        yield ParallelRolloutEvaluator(pool, base, workers=workers, samples=samples, weight=weight, seed=seed)
