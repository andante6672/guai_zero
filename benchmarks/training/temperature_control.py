"""B2.3. Compare two I128 training temperatures at the same deployment settings."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from multiprocessing import get_context

import torch

from benchmarks.training import conditional_eval as dev
from benchmarks.training.action_control import (
    ROOT, PARENT, STAGES, calibration_rows, checkpoint, correction_stats, evaluate_and_pack,
    interaction_stats, validate,
)
from benchmarks.training.conditional_pilot import (
    INTERACTION_SCALE, LR, SEEDS, TRAIN_START, ConditionalPolicy, fit, setup,
)

REFERENCE = ROOT / "b22-interaction-control"
TEMPERATURES = {"T03": .3, "T01": .1}
EVAL_T = .1
FINAL_START = 186720


def snapshot(out, label, seed, stage, smoke):
    folder = out
    if label == "T03":
        folder = out / "reference" if smoke else REFERENCE
    return checkpoint(folder, "I128", seed, stage, smoke)


def check_reference():
    archive = json.loads((REFERENCE / "training.json").read_text(encoding="utf8"))
    sources = {}
    for seed in SEEDS:
        _, _, sources[seed] = setup(PARENT, seed, "I128", .3)
        for stage in STAGES:
            path = checkpoint(REFERENCE, "I128", seed, stage, False)
            validate(path, "I128", seed, stage, sources[seed])
            if sha256(path.read_bytes()).hexdigest() != archive[str(seed)][f"I128-{stage}"]["sha256"]:
                raise ValueError(f"B2.2 reference changed: {path}")
    return sources


def inspect(task):
    out, seed, stages, smoke = task
    torch.set_num_threads(1)
    actor, enemies, source = setup(PARENT, seed, "I128", EVAL_T)
    pairs = []
    features = calibration_rows(actor.parent, enemies, 1 if smoke else 32, pairs)
    if not smoke:
        prior = json.loads((REFERENCE / "training.json").read_text(encoding="utf8"))[str(seed)]
    result = {}
    for stage in stages:
        for label, temperature in TEMPERATURES.items():
            path = snapshot(out, label, seed, stage, smoke)
            saved = validate(path, "I128", seed, stage, source, temperature)
            actor.head.load_state_dict(saved["head"])
            stats = correction_stats(actor, features)
            if not smoke and label == "T03":
                old = prior[f"I128-{stage}"]["calibration"]
                if any(abs(stats[k] - old[k]) > 1e-5 for k in stats):
                    raise ValueError(f"B2.2 calibration changed: {path}")
            # Schedules match via validate(). Different temperatures change even the first rollout.
            log = saved["log"]
            result[f"{label}-{stage}"] = dict(
                calibration=stats, sha256=sha256(path.read_bytes()).hexdigest(),
                interaction=interaction_stats(actor, features, pairs), updates=len(log),
                choices=sum(r["decisions"] for r in log), training_seconds=sum(r["seconds"] for r in log),
                batches=[{k: v for k, v in row.items() if k != "records"} for row in log])
    return result


def initialize(out, stage, means, smoke, variants):
    torch.set_num_threads(1)
    dev.players = {}
    dev.sampled_deals = dev.DEALS
    for seed in SEEDS:
        base, enemies, _ = setup(PARENT, seed, "S", EVAL_T)
        players = {"P": base}
        for label in variants:
            weights = torch.load(snapshot(out, label, seed, stage, smoke), weights_only=True)["head"]
            for centered in (False, True):
                actor = ConditionalPolicy(base.parent, "I128", EVAL_T)
                actor.head.load_state_dict(weights)
                if centered:
                    with torch.no_grad():
                        actor.head[-1].bias.sub_(means[seed][label])
                players[label + ("-centered" if centered else "")] = actor
        dev.players[seed] = players, enemies


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="Separate 16-game pipeline test")
    smoke = parser.parse_args().smoke
    torch.set_num_threads(1)
    out = ROOT / ("b23-temperature-smoke" if smoke else "b23-temperature-control")
    stages = (16,) if smoke else STAGES
    print("Checking B2.2 I128 reference snapshots...", flush=True)
    sources = check_reference()
    tasks = []
    for label, temperature in TEMPERATURES.items():
        if not smoke and label == "T03":
            continue
        folder = out / "reference" if label == "T03" else out
        args = argparse.Namespace(parent=PARENT, out=folder, temperature=temperature, target=stages[-1])
        tasks.extend((args, seed, "I128", 16) for seed in SEEDS)
    print("Training / resuming:", out, "games per seed:", stages[-1], flush=True)
    with ProcessPoolExecutor(2, mp_context=get_context("spawn")) as pool:
        list(pool.map(fit, tasks))
        print("Checking schedules and training-only calibration...", flush=True)
        checks = [(out, seed, stages, smoke) for seed in SEEDS]
        training = dict(zip(SEEDS, pool.map(inspect, checks)))
    summary = dict(smoke=smoke, sources=sources, seeds=SEEDS, stages=stages, model="I128",
                   training_temperatures=TEMPERATURES, evaluation_temperature=EVAL_T,
                   interaction_scale=INTERACTION_SCALE, learning_rate=LR, games_per_update=16,
                   train_start=TRAIN_START, panels={})
    evaluate_and_pack(out, training, summary, tuple(TEMPERATURES), FINAL_START, initialize)


if __name__ == "__main__":
    main()
