"""B2.5 training and same-deal throughput comparison. No benchmark weights are retained."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from copy import deepcopy
from datetime import datetime
from multiprocessing import get_context
import shutil
import subprocess
from time import perf_counter
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import torch

from benchmarks.diagnostics.rollout_profile import profile
from benchmarks.training import large_policy as base
from benchmarks.training.batched_rollout import Backend, CAPACITY
from benchmarks.training.conditional_pilot import peak_mb


@contextmanager
def monitor(out, device):
    """nvidia-smi reports whole-device load, not just this Python process."""
    proc = None
    if device.type == "cuda" and shutil.which("nvidia-smi"):
        try:
            proc = subprocess.Popen(["nvidia-smi", "--query-gpu=timestamp,index,utilization.gpu,memory.used",
                                     "--format=csv,nounits", "--loop-ms=500", "-f", str(out/"gpu.csv")],
                                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        except OSError as exc:
            print("GPU monitoring unavailable:", exc)
    try:
        yield
    finally:
        if proc and proc.poll() is None:
            proc.terminate()
            proc.wait(timeout=10)


def cases(args):
    main = (args.contexts, args.limit, args.wait_ms)
    yield "baseline", False, main
    yield "fast", False, main
    yield "fast", True, main
    for mode in ("residual", "full"):
        yield mode, True, main
        if args.sweep:
            for setting in ((20, 8, .5), (32, 16, 1.), (64, 32, 2.), (64, 64, 3.)):
                if setting != main:
                    yield mode, True, setting


def benchmark(args, out, breakdown=None):
    masks, hardware = base.topology(args.workers, args.affinity)
    cuda = torch.cuda.is_available() if args.device == "auto" else args.device == "cuda"
    device = torch.device("cuda" if cuda else "cpu")
    if cuda:
        torch.backends.cuda.matmul.allow_tf32 = False
        hardware["gpu"] = torch.cuda.get_device_name()
    hardware.update(torch=str(torch.__version__), numpy=np.__version__, device=str(device))
    print("B2.5 hardware", hardware, flush=True)
    report = dict(hardware=hardware, width=args.width, rounds=args.rounds, batch=64, measurements=[])
    report["profile"] = breakdown or profile(args.width)
    torch.set_num_threads(1 if cuda else 2)
    ctx = get_context("spawn")
    assignments = ctx.Queue()
    for mask in masks:
        assignments.put(mask)
    runner = Backend(action_limit=args.action_limit)
    init, initargs = runner.prepare(ctx, masks, base.Residual(args.width).share_memory(),
                                    assignments, device, 64, benchmark=True)
    nets, optimizers = {}, {}
    for seed in base.SEEDS:
        torch.manual_seed(seed)
        nets[seed] = base.Residual(args.width).to(device)
        optimizers[seed] = torch.optim.Adam(nets[seed].parameters(), lr=base.LR)
    report["parameters"] = sum(p.numel() for p in nets[base.SEEDS[0]].parameters())
    print("Warmup: two 64-game on-policy updates", flush=True)
    with monitor(out, device), ProcessPoolExecutor(len(masks), mp_context=ctx,
                                                  initializer=init, initargs=initargs) as pool:
        runner.settings.update(mode="baseline", overlap=False)
        runner.pair(pool, nets, optimizers, 0)
        print("Warmup: worker caches and inference queues", flush=True)
        for mode in ("fast", "full"):
            runner.settings.update(mode=mode)
            runner.collect(pool, nets[901], list(base.deals(901, 0, 64)))
        options = list(cases(args))
        # Start every backend from the same nonzero weights and Adam state on every round.
        for r in range(args.rounds):
            before = deepcopy((nets, optimizers))
            order = [options[0], *options[1+r % (len(options)-1):], *options[1:1+r % (len(options)-1)]]
            for mode, overlap, (contexts, limit, wait) in order:
                runner.settings.update(mode=mode, contexts=contexts, limit=limit, wait_ms=wait, overlap=overlap)
                label = mode + ("-overlap" if overlap else "")
                if mode in ("residual", "full"):
                    label += f"-{contexts}x{limit}-{wait:g}ms"
                if mode == "baseline":
                    current, opts = nets, optimizers
                else:
                    current, opts = deepcopy(before)
                if cuda:
                    torch.cuda.synchronize()
                    torch.cuda.reset_peak_memory_stats()
                start = perf_counter()
                wall = datetime.now().isoformat(timespec="milliseconds")
                metrics = runner.pair(pool, current, opts, (r+1)*64)
                if cuda:
                    torch.cuda.synchronize()
                duration = perf_counter()-start
                fingerprints = [metrics[s].pop("fingerprints") for s in base.SEEDS]
                if mode == "baseline":
                    reference = fingerprints
                equal = sum(a == b for x,y in zip(reference, fingerprints) for a,b in zip(x,y,strict=True))
                def max_error(grad):
                    diffs = []
                    for seed in base.SEEDS:
                        for a,b in zip(nets[seed].parameters(),current[seed].parameters(),strict=True):
                            if grad:
                                a,b = a.grad,b.grad
                            diffs.append((a.detach()-b.detach()).abs().max())
                    return torch.stack(diffs).max().item()
                decisions = sum(row["decisions"] for row in metrics.values())
                record = dict(label=label, round=r, start=wall, seconds=duration, settings=runner.settings.copy(),
                              games_s=128/duration, decisions_s=decisions/duration, updates_s=2/duration,
                              matched_games=equal, max_grad_delta=max_error(True), max_weight_delta=max_error(False),
                              parent_peak_mb=peak_mb(), metrics=metrics)
                if cuda:
                    record["gpu_peak_mb"] = torch.cuda.max_memory_allocated()/2**20
                report["measurements"].append(record)
                print(label, r+1, round(record["games_s"],2), "games/s", equal, "/128 matching", flush=True)
                base.write_json(out/"benchmark.json",report)
                if mode=="fast" and equal!=128:
                    raise ValueError("CPU fast path changed sampled trajectories")
    runner.close()
    assignments.close()
    summary = {}
    for label in dict.fromkeys(row["label"] for row in report["measurements"]):
        subset = [row for row in report["measurements"] if row["label"]==label]
        rate = 128*len(subset)/sum(row["seconds"] for row in subset)
        summary[label] = dict(games_s=rate, speedup=rate/summary["baseline"]["games_s"] if summary else 1.,
                              updates_s=rate/64,
                              max_grad_delta=max(x["max_grad_delta"] for x in subset),
                              matched=sum(x["matched_games"] for x in subset), total=128*len(subset),
                              max_weight_delta=max(x["max_weight_delta"] for x in subset))
    report["summary"] = summary
    base.write_json(out/"benchmark.json",report)
    bundle = out/"results.zip"
    with base.atomic_output(bundle) as stream, ZipFile(stream,"w",ZIP_DEFLATED) as z:
        for f in (out/"benchmark.json",out/"gpu.csv"):
            if f.is_file():
                z.write(f,f.name)
    print("DONE",bundle.resolve(),flush=True)
    return summary


def matrix(args, out):
    """Screen worker counts, then spend repeated comparisons on one topology."""
    _, hardware = base.topology(0, "auto")
    ceiling = min(args.workers or 18, hardware["logical"])
    counts = [n for n in (6, 10, 14, 18) if n <= ceiling] or [ceiling]
    breakdown = profile(args.width)
    screening = {}

    def measure(name, count, affinity, sweep):
        folder = out / name
        folder.mkdir()
        trial = argparse.Namespace(**vars(args))
        trial.workers, trial.affinity, trial.sweep = count, affinity, sweep
        trial.rounds = args.rounds if sweep else 1
        return benchmark(trial, folder, breakdown)

    def screen(count, affinity):
        name = f"{affinity}-{count}"
        summary = measure(name, count, affinity, False)
        # Select only on exact trajectories. This is a timing screen, never promotion.
        rate = max(s["games_s"] for s in summary.values() if s["matched"] == s["total"])
        screening[name] = dict(workers=count, affinity=affinity, games_s=rate)

    for count in counts:
        screen(count, "os")
    def best():
        return max(screening.values(), key=lambda row: row["games_s"])
    if hardware["p"] and hardware["e"]:
        screen(best()["workers"], "auto")
    chosen = best()
    print("Selected for sweep", chosen, flush=True)
    summary = measure("sweep", chosen["workers"], chosen["affinity"], True)
    base.write_json(out/"matrix.json", dict(screening=screening, chosen=chosen, summary=summary))
    bundle = out/"results.zip"
    with base.atomic_output(bundle) as stream, ZipFile(stream, "w", ZIP_DEFLATED) as z:
        for path in sorted(out.rglob("*")):
            if path.suffix in (".json", ".csv"):
                z.write(path, path.relative_to(out))
    print("MATRIX DONE", bundle.resolve(), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", action="store_true", help="Run B2.5 training instead of measuring throughput")
    parser.add_argument("--device", choices=("cpu","auto","cuda"), default="auto")
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--affinity", choices=("auto","os","p"), default="auto")
    parser.add_argument("--width", type=int, choices=(512,1024,1536), default=1024)
    parser.add_argument("--contexts", type=int, default=64)
    parser.add_argument("--limit", type=int, default=32)
    parser.add_argument("--wait-ms", type=float, default=1.)
    parser.add_argument("--action-limit", type=int, default=8192)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--sweep", action="store_true")
    parser.add_argument("--matrix", action="store_true", help="Screen workers up to --workers, then sweep")
    parser.add_argument("--mode", choices=("fast","residual","full"), default="fast")
    parser.add_argument("--serial", action="store_true")
    parser.add_argument("--hours", type=float, default=4.5)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA unavailable. Check the NVIDIA driver and the CUDA build of torch in .venv.")
    if not (0<=args.workers<=64 and 1<=args.contexts<=64 and 1<=args.limit<=64 and
            0<=args.wait_ms<=100 and args.action_limit>=CAPACITY and args.rounds>=1 and
            0<args.hours<float("inf")):
        parser.error("Invalid budget, batch or worker settings")
    if args.matrix and args.train:
        parser.error("The benchmark matrix cannot start training")
    if args.smoke and not args.train:
        parser.error("Use --train --smoke for the short training test")
    if args.train:
        backend = Backend(args.mode,args.contexts,args.limit,args.wait_ms,args.action_limit,not args.serial)
        name = f"b25-{args.width}-{args.mode}" + ("-smoke" if args.smoke else "")
    else:
        name = "b25-bench-"+datetime.now().strftime("%Y%m%d-%H%M%S")
    out = base.ROOT/name
    out.mkdir(exist_ok=args.train,parents=True)
    with base.unattended(out):
        if args.train:
            base.run(args,out,backend)
        elif args.matrix:
            matrix(args,out)
        else:
            benchmark(args,out)


if __name__ == "__main__":
    main()
