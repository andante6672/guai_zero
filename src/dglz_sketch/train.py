"""训练循环：策略交叉熵 + 价值 MSE。

样本里每个候选动作数 K 不一样，所以按 batch 内最大 K 补齐，用 mask 屏蔽。
"""

from __future__ import annotations

import argparse
import pickle
import random
from typing import Optional

import numpy as np

try:
    import torch
    import torch.nn.functional as F
except ModuleNotFoundError as exc:
    raise SystemExit("训练需要 torch，请先 `pip install torch`（Python 3.12 需 torch>=2.2）") from exc

from .encode import ACTION_DIM, STATE_DIM
from .network import PolicyValueNet, save_checkpoint


def make_batch(samples: list[dict], idxs: list[int]):
    b = len(idxs)
    kmax = max(len(samples[i]["pi"]) for i in idxs)
    s = np.zeros((b, STATE_DIM), dtype=np.float32)
    a = np.zeros((b, kmax, ACTION_DIM), dtype=np.float32)
    pi = np.zeros((b, kmax), dtype=np.float32)
    mask = np.zeros((b, kmax), dtype=bool)
    z = np.zeros(b, dtype=np.float32)
    for row, i in enumerate(idxs):
        rec = samples[i]
        k = len(rec["pi"])
        s[row] = rec["s"]
        a[row, :k] = rec["a"]
        pi[row, :k] = rec["pi"]
        mask[row, :k] = True
        z[row] = rec["z"]
    return (
        torch.from_numpy(s),
        torch.from_numpy(a),
        torch.from_numpy(pi),
        torch.from_numpy(mask),
        torch.from_numpy(z),
    )


def train(data_path: str, steps: int = 500, batch_size: int = 32, lr: float = 1e-3,
          out: str = "data/net.pt", device: str = "cpu", seed: int = 0) -> PolicyValueNet:
    with open(data_path, "rb") as f:
        samples: list[dict] = pickle.load(f)
    if not samples:
        raise ValueError("样本为空，先跑 dglz.selfplay")

    torch.manual_seed(seed)
    random.seed(seed)
    net = PolicyValueNet().to(device)
    opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=1e-4)
    net.train()

    for step in range(1, steps + 1):
        idxs = random.sample(range(len(samples)), min(batch_size, len(samples)))
        s, a, pi, mask, z = make_batch(samples, idxs)
        s, a, pi, mask, z = s.to(device), a.to(device), pi.to(device), mask.to(device), z.to(device)

        logits, v = net(s, a, mask)
        logp = F.log_softmax(logits, dim=-1)
        policy_loss = -(pi * logp * mask).sum(dim=-1).mean()
        value_loss = F.mse_loss(v, z)
        loss = policy_loss + value_loss

        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
        opt.step()

        if step % max(1, steps // 10) == 0:
            print(f"step {step:5d} | policy {policy_loss.item():.4f} | value {value_loss.item():.4f}")

    save_checkpoint(out, net)
    print(f"已保存模型到 {out}")
    return net


def main(argv: Optional[list[str]] = None) -> None:
    ap = argparse.ArgumentParser(description="大怪路子策略价值网络训练")
    ap.add_argument("--data", type=str, default="data/selfplay.pkl")
    ap.add_argument("--steps", type=int, default=500)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--out", type=str, default="data/net.pt")
    ap.add_argument("--device", type=str, default="cpu")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    train(args.data, args.steps, args.batch_size, args.lr, args.out, args.device, args.seed)


if __name__ == "__main__":
    main()