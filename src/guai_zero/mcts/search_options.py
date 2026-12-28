"""Shared opt-in hybrid scheduling for search and self-play commands."""
from __future__ import annotations

from argparse import ArgumentParser, Namespace
from concurrent.futures.process import BrokenProcessPool
from contextlib import ExitStack, contextmanager
import sys
from typing import Callable

from ..game import GameEngine
from .cpu_affinity import available_cpus, bind_cpus, detect_cpu_pools, parse_cpu_list
from .parallel_rollout import parallel_rollout
from .run import Evaluator, RolloutEvaluator, uniform_evaluator


def add_hybrid_options(parser: ArgumentParser) -> None:
    group = parser.add_argument_group("hybrid P/E scheduling")
    group.add_argument("--hybrid", action="store_true", help="Opt in to P-core search and E-core rollouts")
    group.add_argument("--p-cpus", type=parse_cpu_list, help="Override the P-core logical CPU list")
    group.add_argument("--e-cpus", type=parse_cpu_list, help="Override the E-core logical CPU list")
    group.add_argument("--rollout-workers", type=int, help="Maximum E-core worker processes")
    group.add_argument("--rollouts-per-leaf", type=int, help="Rollout count per evaluated leaf")
    group.add_argument("--rollout-weight", type=float, help="Rollout share of the network value blend (default: 0.5)")


def validate_hybrid_options(parser: ArgumentParser, args: Namespace, *, network: bool) -> None:
    overrides = (args.p_cpus, args.e_cpus, args.rollout_workers, args.rollouts_per_leaf, args.rollout_weight)
    if not args.hybrid and any(value is not None for value in overrides):
        parser.error("P/E and parallel rollout options require --hybrid")
    if (args.p_cpus is None) != (args.e_cpus is None):
        parser.error("--p-cpus and --e-cpus must be supplied together")
    if args.p_cpus and args.p_cpus & args.e_cpus:
        parser.error("P-core and E-core CPU lists must not overlap")
    if any(count is not None and count < 1 for count in (args.rollout_workers, args.rollouts_per_leaf)):
        parser.error("Worker and rollout counts must be positive")
    if args.rollout_weight is not None and (not network or not 0 < args.rollout_weight <= 1):
        parser.error("--rollout-weight requires a network and a value in (0, 1]")


def _cpu_pools(args: Namespace) -> tuple[frozenset[int], frozenset[int]]:
    allowed = available_cpus()
    if args.p_cpus is None:
        try:
            p_cpus, e_cpus = detect_cpu_pools(allowed)
        except (FileNotFoundError, ValueError) as exc:
            raise OSError("Could not read P/E CPU topology") from exc
        if not p_cpus or not e_cpus or p_cpus & e_cpus:
            raise OSError("No disjoint P/E CPU pools detected within the available CPU set")
    else:
        p_cpus, e_cpus = args.p_cpus, args.e_cpus
        unavailable = (p_cpus | e_cpus) - allowed
        if unavailable:
            raise ValueError(f"Selected logical CPUs are unavailable: {sorted(unavailable)}")
    return p_cpus, e_cpus


@contextmanager
def search_evaluator(
    parser: ArgumentParser, args: Namespace, engine: GameEngine, *,
    make_network: Callable[[], Evaluator] | None = None, serial_rollout: bool = False, seed: int = 0,
):
    """Create one evaluator and one worker pool for a full CLI invocation."""
    def use_standard() -> Evaluator:
        if make_network is not None:
            return make_network()
        return RolloutEvaluator(engine, seed) if serial_rollout else uniform_evaluator

    if not args.hybrid:
        yield use_standard()
        return

    base = uniform_evaluator

    def evaluate_base(state, actions):
        return base(state, actions)

    with ExitStack() as resources:
        try:
            p_cpus, e_cpus = _cpu_pools(args)
            limit = min(len(e_cpus), 61) if sys.platform == "win32" else len(e_cpus)
            workers = min(args.rollout_workers or limit, limit)
            samples = args.rollouts_per_leaf or workers
            resources.enter_context(bind_cpus(p_cpus))
            weight = (args.rollout_weight or 0.5) if make_network is not None else 1.0
            evaluator = resources.enter_context(
                parallel_rollout(engine, e_cpus, evaluate_base,
                                 workers=workers, samples=samples, weight=weight, seed=seed))
        except ValueError as exc:
            parser.error(str(exc))
        except (OSError, AttributeError, BrokenProcessPool) as exc:
            if args.p_cpus is not None:
                parser.error(f"Cannot apply the requested P/E affinity: {exc}")
            resources.close()
            print(f"Hybrid scheduling unavailable ({exc}). Using the standard evaluator.", file=sys.stderr)
            yield use_standard()
            return

        print(f"Hybrid scheduling: P CPUs {sorted(p_cpus)}, E CPUs {sorted(e_cpus)}, "
              f"{min(workers, samples)} workers, {samples} rollouts per leaf.", file=sys.stderr)
        if make_network is not None:
            base = make_network()
        yield evaluator
