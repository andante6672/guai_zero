"""Train a six-player policy/value network on self-play samples."""
from __future__ import annotations

import argparse
from pathlib import Path
from random import Random
from typing import Sequence

import numpy as np
import torch
from torch.nn import functional as F

from .encoder.features import ACTION_DIM, STATE_DIM, action_features, observation_features, state_features
from .game.state import GameState
from .network import PolicyValueNet, load_checkpoint, save_checkpoint
from .training_data import Sample, load_samples


def make_batch(samples: Sequence[Sample]):
    count = len(samples)
    width = max(len(sample.actions) for sample in samples)
    states = np.empty((count, STATE_DIM), dtype=np.float32)
    actions = np.zeros((count, width, ACTION_DIM), dtype=np.float32)
    policy = np.zeros((count, width), dtype=np.float32)
    mask = np.zeros((count, width), dtype=bool)
    values = np.empty(count, dtype=np.float32)
    for row, sample in enumerate(samples):
        position = sample.position
        states[row] = state_features(position) if isinstance(position, GameState) else observation_features(position)
        size = len(sample.actions)
        actions[row, :size] = action_features(sample.actions)
        policy[row, :size] = sample.policy
        mask[row, :size] = True
        values[row] = sample.value
    return tuple(torch.from_numpy(array) for array in (states, actions, policy, mask, values))


def train(
    samples: list[Sample], out: Path, *, steps: int = 100, batch_size: int = 32,
    lr: float = 1e-3, seed: int = 0, device: str = "cpu", initial: Path | None = None,
) -> PolicyValueNet:
    modes = {isinstance(sample.position, GameState) for sample in samples}
    if len(modes) != 1 or steps < 1 or batch_size < 1 or lr <= 0:
        raise ValueError("Expected one observation mode, positive steps, batch size and learning rate")
    reveal = modes.pop()
    torch.manual_seed(seed)
    rng = Random(seed)
    model = (PolicyValueNet(reveal=reveal).to(device) if initial is None
             else load_checkpoint(initial, device))
    if model.reveal != reveal:
        raise ValueError("Checkpoint and samples use different observation modes")
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    for step in range(1, steps + 1):
        s, a, policy, mask, target = (
            tensor.to(device) for tensor in make_batch(rng.sample(samples, min(len(samples), batch_size))))
        logits, values = model(s, a, mask)
        logp = F.log_softmax(logits, dim=-1).masked_fill(~mask, 0)
        policy_loss = -(policy * logp).sum(dim=-1).mean()
        value_loss = F.mse_loss(values, target)
        loss = policy_loss + value_loss
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite training loss")
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
        optimizer.step()
        if step == 1 or step == steps or step % max(1, steps // 10) == 0:
            print(f"{step}/{steps} policy={policy_loss.item():.4f} value={value_loss.item():.4f}")
    save_checkpoint(out, model)
    return model.eval()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--init", type=Path)
    args = parser.parse_args(argv)
    train(load_samples(args.data), args.out, steps=args.steps, batch_size=args.batch_size,
          lr=args.lr, device=args.device, seed=args.seed, initial=args.init)


if __name__ == "__main__":
    main()
