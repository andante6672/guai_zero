"""Replay the frozen singleton baseline or its action readout versus H1 on both sides."""
import argparse
import json
from pathlib import Path

import torch

from benchmarks.training.singleton_pilot import SingletonPolicy
from guai_zero.network import load_checkpoint
from guai_zero.replay import write_html
from guai_zero.replay.record import record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--leader", type=int, choices=range(6), default=0)
    parser.add_argument("--model-seed", type=int, default=901)
    sources = parser.add_mutually_exclusive_group()
    sources.add_argument("--singleton", type=Path, default=Path("data/training/mac-split-singleton-20261230"))
    sources.add_argument("--residual", type=Path, help="Paired action-readout experiment directory")
    parser.add_argument("--out", type=Path, default=Path("data/replays"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    seed = str(args.model_seed)
    source = args.residual or args.singleton
    prefix = "residual" if args.residual else "single"
    for path in sorted(source.glob(f"{prefix}-*/metrics.json")):
        report = json.loads(path.read_text())
        if seed in report["weights"]:
            break
    else:
        parser.error(f"No {prefix} weights for seed {seed} in {source}")
    model = load_checkpoint(Path(report["parent"]) / f"actor-{seed}.pt")
    actor = SingletonPolicy(model, report["weights"][seed])
    label, name = ("动作评分层", "residual") if args.residual else ("第 4 批", "model")
    if report.get("rank_sum"):
        label, name = "实体牌点数", "rank-sum"
    if report.get("split_cost"):
        label, name = "拆牌代价", "split-cost"
    for team in (0, 1):
        game = record(args.seed, args.leader, evaluator=actor, model_team=team)
        game["policy"] = f"{label} · {seed} {'橙队' if team else '绿队'} 对 H1"
        path = args.out / f"{name}-{seed}-{args.seed}-{args.leader}-team{team}.html"
        write_html(game, path)


if __name__ == "__main__":
    main()
