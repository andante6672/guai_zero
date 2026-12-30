"""One matched round of H1 labels on student paths versus fresh H1 paths."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from multiprocessing import get_context
from pathlib import Path
from random import Random

import torch

from guai_zero.learning.behavior_cloning import batches, train_epoch, validate
from guai_zero.learning.demonstrations import demonstrate
from guai_zero.network import NetEvaluator, load_checkpoint, save_checkpoint
from guai_zero.training_data import load_samples, save_samples


def setup(args, seeds):
    global policies, output
    torch.set_num_threads(1)
    output = args.out
    policies = {}
    for seed in seeds:
        model = load_checkpoint(args.models / f"actor-{seed}.pt")
        if model.reveal:
            raise ValueError("Expected observation-only students")
        policies[seed] = NetEvaluator(model)


def collect(deal):
    side = deal // 6 % 2
    info = {}
    for name in ("teacher", *policies):
        def student(obs, moves):
            return moves[int(policies[name](obs, moves)[0].argmax())]
        rows, info[name] = demonstrate(deal, student=None if name == "teacher" else student, side=side)
        save_samples(output / f"{name}-{deal}.pkl", rows)
    return info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--arena", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--start", type=int, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    base = json.loads((args.models / "training.json").read_text())
    prior = json.loads((args.arena / "metrics.json").read_text())
    used = {d for start in prior["starts"] for d in range(start, start+48)}
    deals = list(range(args.start, args.start+96))
    if set(deals).intersection(used) or set(deals).intersection(base["train"] + base["validation"]):
        parser.error("Use fresh deals for supplemental demonstrations")
    args.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    seeds = list(base["runs"])
    with ProcessPoolExecutor(args.workers, mp_context=get_context("spawn"), initializer=setup,
                             initargs=(args, seeds)) as pool:
        records = list(pool.map(collect, deals))
    (args.out / "records.json").write_text(json.dumps(records) + "\n")
    print("Collected", len(records), flush=True)
    data = Path(base["data"])
    original = list(batches(r for d in base["train"] for r in load_samples(data / f"{d}.pkl")))
    validation = list(batches(r for d in base["validation"] for r in load_samples(data / f"{d}.pkl")))
    for mode in ("teacher", "student"):
        out = args.out / mode
        out.mkdir()
        report = dict(train=base["train"] + deals, validation=base["validation"],
                      parent=str(args.models), epochs=4, lr=0.0005, runs={}, added={})
        for seed in seeds:
            source = "teacher" if mode == "teacher" else seed
            extra = []
            for deal, record in zip(deals, records):
                count = min(record["teacher"]["choices"], record[seed]["choices"])
                rows = load_samples(args.out / f"{source}-{deal}.pkl")
                extra.extend(Random(deal).sample(rows, count))
            report["added"][seed] = len(extra)
            train = original + list(batches(extra))
            rng = Random(int(seed))
            model = load_checkpoint(args.models / f"actor-{seed}.pt")
            optimizer = torch.optim.AdamW(model.parameters(), lr=report["lr"])
            log = []
            for _ in range(report["epochs"]):
                loss = train_epoch(model, optimizer, train, rng)
                log.append(dict(train_loss=loss, **validate(model, validation)))
            print(mode, seed, len(extra), log[-1], flush=True)
            save_checkpoint(out / f"actor-{seed}.pt", model)
            report["runs"][seed] = log
        (out / "training.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
