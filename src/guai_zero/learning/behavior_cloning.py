"""Policy-only cloning of H1 decisions, grouped by candidate count."""
import argparse
import json
from pathlib import Path
from random import Random

import numpy as np
import torch
from torch.nn import functional as F

from guai_zero.encoder.features import N_FACES
from guai_zero.game import Observation
from guai_zero.network import PolicyValueNet, remaining_faces, save_checkpoint
from guai_zero.train import make_batch
from guai_zero.training_data import load_samples


def read_splits(root):
    manifest = json.loads((root / "deals.json").read_text())
    train, validation = ([row["deal"] for row in manifest[key]] for key in ("train", "validation"))
    if not train or not validation or len(set(train + validation)) != len(train) + len(validation):
        raise ValueError("Expected two nonempty splits with distinct deals")
    return train, validation


def batches(rows):
    """Encode once on CPU. Keep all legal moves, including rare large leads."""
    rows = sorted(rows, key=lambda row: len(row.actions))
    if not rows or len(rows[0].actions) < 2:
        raise ValueError("Expected decisions with at least two candidates")
    end = len(rows)
    while end:
        start = max(0, end - min(64, max(1, 16384 // len(rows[end - 1].actions))))
        group = rows[start:end]
        contexts = []
        for sample in group:
            obs = sample.position
            if not isinstance(obs, Observation) or obs.player != obs.curr_player:
                raise ValueError("Expected an acting seat's observation")
            if sample.policy.shape != (len(sample.actions),):
                raise ValueError("Expected a decision over legal candidates")
            if not np.isin(sample.policy, (0, 1)).all() or sample.policy.sum() != 1:
                raise ValueError("Expected a single teacher action")
            last = obs.last_non_pass_player
            contexts.append(0 if last < 0 else 1 if last % 2 == obs.player % 2 else 2)
        states, actions, selected, mask, _ = make_batch(group)
        yield states, actions, selected.argmax(1), mask, torch.tensor(contexts)
        end = start


@torch.inference_mode()
def validate(model, data):
    model.eval()
    correct = torch.zeros(3, dtype=torch.long)
    total = torch.zeros_like(correct)
    finish = missed = 0
    loss = 0.
    for states, actions, labels, mask, context in data:
        logits, _ = model(states, actions, mask)
        loss += F.cross_entropy(logits, labels, reduction="sum").item()
        prediction = logits.argmax(1)
        if model.pass_head is not None:
            # Decode by category first, retaining the original choice on a tie.
            passed = actions[..., N_FACES].bool() & mask
            probs = logits.softmax(1).double()
            plays = probs.masked_fill(passed, 0)
            change = passed.gather(1, prediction[:, None]).squeeze(1) & (
                plays.sum(1) > probs.masked_fill(~passed, 0).sum(1))
            prediction = torch.where(change, plays.argmax(1), prediction)
        hits = prediction == labels
        selected = actions[torch.arange(len(labels)), labels].unsqueeze(1)
        finishes = (remaining_faces(states, selected) == 0).all(-1).squeeze(1)
        finish += int(finishes.sum())
        missed += int((finishes & ~hits).sum())
        total += torch.bincount(context, minlength=3)
        correct += torch.bincount(context[hits], minlength=3)
    return dict(loss=loss / total.sum().item(), accuracy=correct.sum().item() / total.sum().item(),
                finish=finish, missed=missed,
                by_context={k: dict(count=int(n), correct=int(c)) for k, n, c in
                            zip(("lead", "teammate", "opponent"), total, correct)})


def train_epoch(model, optimizer, data, rng):
    """Accumulate small, wide batches so they do not get one full step each."""
    model.train()
    rng.shuffle(data)
    optimizer.zero_grad(set_to_none=True)
    count = pending = 0
    total = 0.
    for i, (states, actions, labels, mask, _) in enumerate(data):
        logits, _ = model(states, actions, mask)
        loss = F.cross_entropy(logits, labels, reduction="sum")
        if not torch.isfinite(loss):
            raise ValueError("Non-finite cloning loss")
        loss.backward()
        total += loss.item()
        count += len(labels)
        pending += len(labels)
        if pending >= 64 or i == len(data) - 1:
            for param in model.parameters():
                if param.grad is not None:
                    param.grad.div_(pending)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5, error_if_nonfinite=True)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            pending = 0
    return total / count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--seeds", type=int, nargs="+", default=[901, 907])
    parser.add_argument("--remaining-hand", action="store_true",
                        help="Include the acting hand after each candidate in policy scoring")
    parser.add_argument("--pass-head", action="store_true",
                        help="Learn whether to pass separately from which cards to play")
    args = parser.parse_args()
    if args.epochs < 1 or len(set(args.seeds)) != len(args.seeds):
        parser.error("Use positive epochs and distinct seeds")
    torch.set_num_threads(2)
    train_ids, validation_ids = read_splits(args.data)
    args.out.mkdir(parents=True, exist_ok=False)

    def prepare(deals):
        return list(batches(row for d in deals for row in load_samples(args.data / f"{d}.pkl")))

    train = prepare(train_ids)
    validation = prepare(validation_ids)
    report = dict(data=str(args.data), train=train_ids, validation=validation_ids,
                  epochs=args.epochs, lr=1e-3, remaining_hand=args.remaining_hand,
                  pass_head=args.pass_head, runs={})
    for seed in args.seeds:
        torch.manual_seed(seed)
        rng = Random(seed)
        model = PolicyValueNet(reveal=False)
        model.enable_context_weights()
        if args.remaining_hand:
            model.enable_remaining_hand()
        if args.pass_head:
            model.enable_pass_head()
        optimizer = torch.optim.AdamW(model.parameters(), lr=report["lr"])
        log = [validate(model, validation)]
        order = train.copy()
        for epoch in range(args.epochs):
            loss = train_epoch(model, optimizer, order, rng)
            entry = dict(train_loss=loss, **validate(model, validation))
            log.append(entry)
            print(seed, epoch + 1, entry["loss"], entry["accuracy"], flush=True)
        save_checkpoint(args.out / f"actor-{seed}.pt", model)
        report["runs"][seed] = log
        (args.out / "training.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
