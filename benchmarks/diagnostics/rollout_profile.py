"""Small single-worker breakdown, kept separate from uninstrumented throughput trials."""
import cProfile
from pathlib import Path
import pstats
from queue import Queue

import torch

from benchmarks.training import large_policy as base


def profile(width=1024):
    torch.set_num_threads(1)
    assignments = Queue()
    assignments.put(())
    base.initialize(base.Residual(width), assignments)
    jobs = list(base.deals(base.SEEDS[0], 0, 16))
    base.play(jobs[0])
    profiler = cProfile.Profile()
    with profiler:
        games = [base.play(job) for job in jobs]
    stats = pstats.Stats(profiler)
    # Inclusive times overlap. Use file + function rather than line numbers.
    keys = {("game_play", "get_legal_actions"), ("game_play", "step"),
            ("game_play", "observe"), ("large_policy", "forward"), ("large_policy", "scores"),
            ("network", "forward"), ("singleton_pilot", "scores"), ("teacher_arena", "rule_choice"),
            ("actor_critic_pilot", "select"), ("features", "observation_features"),
            ("features", "action_features"), ("singleton_pilot", "rank_sum"),
            ("singleton_pilot", "split_count")}
    timings = {}
    for (file, line, fn), (_, calls, own, cumulative, _) in stats.stats.items():
        module = Path(file).stem
        if (module, fn) in keys:
            timings[f"{module}.{fn}"] = dict(calls=calls, inclusive_s=cumulative, self_s=own)
    traces = [t for _, t in games if t]
    return dict(seconds=stats.total_tt, games=len(games), decisions=sum(len(t[0]) for t in traces),
                trace_bytes=sum(x.nbytes for t in traces for x in t),
                largest_move_set=int(max(t[3][:, 0].max() for t in traces)), functions=timings)


if __name__ == "__main__":
    import json
    print(json.dumps(profile(), indent=2))
