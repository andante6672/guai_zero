#!/usr/bin/env python3
"""给一副明牌残局，打印一条完整应对线。

用法：
    python scripts/demo_endgame.py --endgame data/endgames/example_last_card.json --sims 50
    python scripts/demo_endgame.py --endgame data/endgames/example_midgame.json --sims 200
    python scripts/demo_endgame.py --endgame ... --evaluator uniform     # 最便宜的对照
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from dglz_sketch.evaluate import solve_endgame  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--endgame", required=True)
    ap.add_argument("--sims", type=int, default=200)
    ap.add_argument("--evaluator", choices=["rollout", "uniform", "net"], default="rollout")
    ap.add_argument("--net", default=None)
    args = ap.parse_args()
    solve_endgame(args.endgame, sims=args.sims, evaluator=args.evaluator, net_path=args.net)


if __name__ == "__main__":
    main()