"""双塔网络：状态塔 + 动作塔，输出每个候选动作的 logit 与状态价值。

只在装了 torch 的环境里导入。搜索和自对弈不需要它。
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

try:
    import torch
    import torch.nn as nn
except ModuleNotFoundError as exc:      # 只跑规则/搜索/残局时不该被 torch 拦住
    raise SystemExit("训练与网络推理需要 torch，请先 `pip install torch`（Python 3.12 需 torch>=2.2）") from exc

from .encode import ACTION_DIM, STATE_DIM, moves_matrix, state_features
from .rules import DEFAULT_RULES, RuleSet
from .state import GameState


class PolicyValueNet(nn.Module):
    def __init__(self, state_dim: int = STATE_DIM, action_dim: int = ACTION_DIM, hidden: int = 256):
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Linear(state_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
        )
        self.act = nn.Sequential(
            nn.Linear(action_dim, 128), nn.ReLU(),
            nn.Linear(128, 128), nn.ReLU(),
        )
        self.score = nn.Sequential(
            nn.Linear(hidden + 128, 256), nn.ReLU(),
            nn.Linear(256, 1),
        )
        self.value = nn.Sequential(
            nn.Linear(hidden, 128), nn.ReLU(),
            nn.Linear(128, 1), nn.Tanh(),
        )

    def forward(self, s: torch.Tensor, a: torch.Tensor, mask: torch.Tensor | None = None):
        """s: (B, STATE_DIM)  a: (B, K, ACTION_DIM)  mask: (B, K) bool"""
        h = self.trunk(s)                       # (B, H)
        if a.dim() == 2:
            a = a.unsqueeze(0)
        b, k, _ = a.shape
        e = self.act(a)                         # (B, K, 128)
        hh = h.unsqueeze(1).expand(b, k, -1)
        logits = self.score(torch.cat([hh, e], dim=-1)).squeeze(-1)   # (B, K)
        if mask is not None:
            logits = logits.masked_fill(~mask, -1e9)
        v = self.value(h).squeeze(-1)           # (B,)
        return logits, v


class NetEvaluator:
    """把网络包装成 MCTS 认识的那个协议。"""

    def __init__(self, net: PolicyValueNet, rules: RuleSet = DEFAULT_RULES, device: str = "cpu", reveal: bool = True):
        self.net = net.to(device).eval()
        self.rules = rules
        self.device = device
        self.reveal = reveal

    @torch.no_grad()
    def __call__(self, state: GameState, moves: Sequence[np.ndarray]):
        s = torch.from_numpy(state_features(state, reveal=self.reveal)).float().unsqueeze(0).to(self.device)
        a = torch.from_numpy(moves_matrix(moves, self.rules)).float().unsqueeze(0).to(self.device)
        logits, v = self.net(s, a)
        probs = torch.softmax(logits, dim=-1).squeeze(0).cpu().numpy().astype(np.float32)
        return probs, float(v.item())


def save_checkpoint(path: str, net: PolicyValueNet) -> None:
    torch.save({"state_dict": net.state_dict(), "state_dim": STATE_DIM, "action_dim": ACTION_DIM}, path)


def load_checkpoint(path: str, device: str = "cpu") -> PolicyValueNet:
    ckpt = torch.load(path, map_location=device)
    net = PolicyValueNet(ckpt.get("state_dim", STATE_DIM), ckpt.get("action_dim", ACTION_DIM))
    net.load_state_dict(ckpt["state_dict"])
    return net.to(device)