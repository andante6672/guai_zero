"""Offline B2.1 action control and B2.2 state/action interaction comparison."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from itertools import combinations
import json
from multiprocessing import get_context
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
import torch

from benchmarks.training import conditional_eval as dev
from benchmarks.training.conditional_pilot import (
    ConditionalPolicy, GamePlay, ArenaEngine, INTERACTION_SCALE, LR, SEEDS, TRAIN_START,
    atomic_output, fit, schedule, setup,
)

ROOT = Path("data/training")
PARENT = ROOT / "win-b2-split-cost-20270101/single-main/metrics.json"
REFERENCE = ROOT / "win-b21-t03-20270101"
STAGES = (256, 1024, 4096, 16384)
VARIANTS = ("A128", "N128")
FINAL_START = 186336
ACTION_REFERENCE = ROOT / "b21-action-control"
INTERACTION_START = 186528


def checkpoint(out, variant, seed, stage, smoke, interaction=False):
    folder = out
    if not smoke:
        if variant == "N128":
            folder = REFERENCE
        elif interaction and variant == "A128":
            folder = ACTION_REFERENCE
    return folder / f"{variant}-16-{seed}" / ("progress.pt" if smoke else f"{stage}.pt")


def validate(path, variant, seed, stage, source, temperature=.3):
    saved = torch.load(path, weights_only=True)
    expected = dict(source=source, seed=seed, variant=variant, games=16, lr=LR,
                    train_start=TRAIN_START, rng="per-deal-v1", temperature=temperature)
    if variant == "I128":
        expected["interaction_scale"] = INTERACTION_SCALE
    log = saved["log"]
    if saved["config"] != expected or saved["offset"] != stage or len(log)*16 != stage:
        raise ValueError(f"Training configuration mismatch: {path}")
    for i, row in enumerate(log):
        actual = [(r["deal"], r["team"], r["opponent"]) for r in row["records"]]
        if (row["games"] != (i+1)*16 or actual != list(schedule(seed, i*16, 16))
                or not 0 <= row["logp_error"] < 1e-5):
            raise ValueError(f"Invalid schedule or probability at {path}, batch {i+1}")
    if not all(torch.isfinite(x).all() for x in saved["head"].values()):
        raise ValueError(f"Nonfinite weights: {path}")
    return saved


@torch.no_grad()
def calibration_rows(parent, enemies, deals, pairs=None):
    """Use the same frozen P trajectories and best split candidate as experiment 109."""
    env = GamePlay()
    env.engine = ArenaEngine()
    rows = []
    for deal in range(TRAIN_START, TRAIN_START + deals):
        for opp in ("rule", "history"):
            for team in (0, 1):
                def select(obs, moves):
                    if len(moves) == 1:
                        return moves[0]
                    if obs.player % 2 != team:
                        return enemies[opp](obs, moves)
                    z, _, state, action, d = parent.scores(obs, moves, return_embeddings=True)
                    split = d > 0
                    if split.any() and not split.all():
                        top = z.masked_fill(~split, -torch.inf).argmax()
                        rows.append(torch.cat((state, action[top], d[top, None])))
                        if pairs is not None:
                            same = d == d[top]
                            same[top] = False
                            if same.any():
                                other = z.masked_fill(~same, -torch.inf).argmax()
                                pairs.append((len(rows)-1, action[other].clone()))
                    return moves[z.softmax(0).argmax()]

                env.run_episode(select, deal, deal % 6)
        env.engine.moves.cache_clear()
    return torch.stack(rows)


@torch.no_grad()
def correction_stats(actor, features):
    h = actor.model.hidden
    values = actor.unit_correction(features[:, :h], features[:, h:-1], features[:, -1])
    return dict(mean=values.mean().item(), std=values.std().item(), count=len(values))


@torch.no_grad()
def interaction_stats(actor, features, pairs):
    """Change in the top two equal-d candidates' gap when fixing the state to its mean."""
    if not pairs:
        return dict(count=0)
    h = actor.model.hidden
    selected = features[[i for i, _ in pairs]]
    best, other = selected[:, h:-1], torch.stack([a for _, a in pairs])
    d = selected[:, -1]

    def gap(s):
        return actor.unit_correction(s, best, d) - actor.unit_correction(s, other, d)

    change = gap(selected[:, :h]) - gap(features[:, :h].mean(0))
    return dict(count=len(pairs), gap_change_rms=change.square().mean().sqrt().item())


def inspect_seed(task):
    out, seed, stages, smoke, variants = task
    interaction = "I128" in variants
    torch.set_num_threads(1)
    base, enemies, source = setup(PARENT, seed, "S", .3)
    pairs = [] if interaction else None
    features = calibration_rows(base.parent, enemies, 1 if smoke else 32, pairs)
    if interaction and not smoke:
        archived = json.loads((ACTION_REFERENCE / "training.json").read_text())[str(seed)]
    result = {}
    for stage in stages:
        first = None
        for variant in variants:
            path = checkpoint(out, variant, seed, stage, smoke, interaction)
            saved = validate(path, variant, seed, stage, source)
            actor = ConditionalPolicy(base.parent, variant, .3)
            actor.head.load_state_dict(saved["head"])
            log = saved["log"]
            if first is not None and first != log[0]["records"]:
                raise ValueError("Zero-initialized policies produced different first batches")
            first = log[0]["records"]
            stats = correction_stats(actor, features)
            if variant == "N128" and stage in (4096, 16384):
                old = json.loads((REFERENCE / "calibration.json").read_text())[str(seed)]
                if (stats["count"] != old["states"] or
                        abs(stats["mean"] - old["params"][f"N128-{stage}"]["mean"]) > 1e-5):
                    raise ValueError("Could not reproduce the original N128 calibration")
            key = f"{variant}-{stage}"
            if interaction and not smoke and variant in VARIANTS:
                old = archived[key]["calibration"]
                if any(abs(stats[k] - old[k]) > 1e-5 for k in stats):
                    raise ValueError(f"Calibration changed: {path}")
            result[key] = dict(
                calibration=stats, sha256=sha256(path.read_bytes()).hexdigest(),
                updates=len(log), choices=sum(r["decisions"] for r in log),
                training_seconds=sum(r["seconds"] for r in log),
                batches=[{k: v for k, v in row.items() if k != "records"} for row in log])
            if interaction:
                result[key]["interaction"] = interaction_stats(actor, features, pairs)
    return result


def init_eval(out, stage, means, smoke, variants=VARIANTS):
    torch.set_num_threads(1)
    dev.players = {}
    dev.sampled_deals = dev.DEALS
    for seed in SEEDS:
        base, enemies, _ = setup(PARENT, seed, "S", .3)
        players = {"P": base}
        for variant in variants:
            path = checkpoint(out, variant, seed, stage, smoke, "I128" in variants)
            weights = torch.load(path, weights_only=True)["head"]
            for centered in (False, True):
                actor = ConditionalPolicy(base.parent, variant, .3)
                actor.head.load_state_dict(weights)
                if centered:
                    with torch.no_grad():
                        actor.head[-1].bias.sub_(means[seed][variant])
                players[variant + ("-centered" if centered else "")] = actor
        dev.players[seed] = players, enemies


def summarize(rows, variants=VARIANTS):
    """Subtract paired deal margins before aggregating seeds and bootstrapping."""
    tables = {}
    for suffix in ("", "-centered"):
        for seed in map(str, SEEDS):
            for variant in variants:
                name = variant + suffix
                tables.setdefault(name, {})[seed] = dev.differences(rows, seed, name)
            for left, right in combinations(variants, 2):
                delta = f"{right}-minus-{left}{suffix}"
                tables.setdefault(delta, {})[seed] = {
                    k: x - tables[left + suffix][seed][k]
                    for k, x in tables[right + suffix][seed].items()}
    for data in tables.values():
        data["combined"] = {k: np.mean([v[k] for v in data.values()], axis=0)
                            for k in next(iter(data.values()))}
    return {name: {s: {k: dev.interval(v) for k, v in metrics.items()}
                   for s, metrics in data.items()} for name, data in tables.items()}


def write_json(path, obj):
    with atomic_output(path) as stream:
        stream.write(json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2).encode("utf8"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="Separate 16-game pipeline test")
    parser.add_argument("--interaction", action="store_true", help="Train I128 against saved A128/N128")
    args = parser.parse_args()
    smoke = args.smoke
    variants = (*VARIANTS, "I128") if args.interaction else VARIANTS
    name = "b22-interaction" if args.interaction else "b21-action"
    out = ROOT / (name + ("-smoke" if smoke else "-control"))
    out.mkdir(parents=True, exist_ok=True)
    stages = (16,) if smoke else STAGES
    torch.set_num_threads(1)
    references = VARIANTS if args.interaction else ("N128",)
    print("Checking reference snapshots:", references, flush=True)
    if args.interaction:
        archive = json.loads((ACTION_REFERENCE / "training.json").read_text())
    sources = {}
    for seed in SEEDS:
        _, _, sources[seed] = setup(PARENT, seed, "N128", .3)
        for variant in references:
            for stage in STAGES:
                path = checkpoint(out, variant, seed, stage, False, args.interaction)
                validate(path, variant, seed, stage, sources[seed])
                if args.interaction:
                    prior = archive[str(seed)][f"{variant}-{stage}"]
                    if sha256(path.read_bytes()).hexdigest() != prior["sha256"]:
                        raise ValueError(f"Reference snapshot changed: {path}")
    if not (REFERENCE / "calibration.json").is_file():
        raise FileNotFoundError(REFERENCE / "calibration.json")

    train_args = argparse.Namespace(parent=PARENT, out=out, target=stages[-1], temperature=.3)
    tasks = [(train_args, seed, v, 16) for v in variants for seed in SEEDS
             if smoke or v not in references]
    # Only progress.pt is committed. The per-deal RNG replays an interrupted batch
    # deterministically. Never promote or discard an unverified temporary file.
    print("Training / resuming:", out, "games per seed:", stages[-1], flush=True)
    with ProcessPoolExecutor(2, mp_context=get_context("spawn")) as pool:
        list(pool.map(fit, tasks))
        print("Verifying schedules and calibrating on training deals...", flush=True)
        checks = [(out, s, stages, smoke, variants) for s in SEEDS]
        training = dict(zip(SEEDS, pool.map(inspect_seed, checks)))
    summary = dict(smoke=smoke, sources=sources, seeds=SEEDS, stages=stages, temperature=.3,
                   learning_rate=LR, games_per_update=16, train_start=TRAIN_START, panels={})
    if args.interaction:
        summary["interaction_scale"] = INTERACTION_SCALE
    final_start = INTERACTION_START if args.interaction else FINAL_START
    evaluate_and_pack(out, training, summary, variants, final_start, init_eval)


def evaluate_and_pack(out, training, summary, variants, final_start, initializer):
    """Pair all models on each deal and cache only complete panels."""
    write_json(out / "training.json", training)
    smoke, stages = summary["smoke"], summary["stages"]
    panels = [(f"dev-{stage}", stage, dev.DEV_START, 2 if smoke else dev.DEALS) for stage in stages]
    if not smoke:
        panels.append(("final-192", stages[-1], final_start, 192))
    for name, stage, start, count in panels:
        records = [training[s][f"{v}-{stage}"] for s in SEEDS for v in variants]
        means = {s: {v: training[s][f"{v}-{stage}"]["calibration"]["mean"] for v in variants}
                 for s in SEEDS}
        meta = dict(start=start, count=count, stage=stage, models=[r["sha256"] for r in records],
                    means={str(s): m for s, m in means.items()})
        if "evaluation_temperature" in summary:
            meta["evaluation_temperature"] = summary["evaluation_temperature"]
        path = out / f"{name}.json"
        print("Evaluation:", name, count, "deals", flush=True)
        if path.exists():
            prior = json.loads(path.read_text(encoding="utf8"))
            if prior["meta"] != meta:
                raise ValueError(f"Stale evaluation: {path}")
            rows = prior["rows"]
        else:
            with ProcessPoolExecutor(6, mp_context=get_context("spawn"), initializer=initializer,
                                     initargs=(out, stage, means, smoke, variants)) as pool:
                rows = list(pool.map(dev.evaluate, range(start, start+count)))
            write_json(path, dict(meta=meta, rows=rows))
        if [r["deal"] for r in rows] != list(range(start, start+count)):
            raise ValueError(f"Incomplete evaluation: {path}")
        summary["panels"][name] = summarize(rows, variants)
        for ref in variants[:-1]:
            key = f"{variants[-1]}-minus-{ref}-centered"
            print(key, "fixed opponents:", summary["panels"][name][key]["combined"]["gain"], flush=True)
    write_json(out / "summary.json", summary)
    bundle = out / "results.zip"
    with atomic_output(bundle) as stream, ZipFile(stream, "w", ZIP_DEFLATED) as archive:
        for name in ["training", "summary"] + list(summary["panels"]):
            archive.write(out / f"{name}.json", f"{name}.json")
    print("DONE", bundle.resolve())


if __name__ == "__main__":
    main()
