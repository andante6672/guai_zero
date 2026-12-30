"""Generate a self-contained HTML replay without training dependencies."""
import argparse
from pathlib import Path

from . import write_html
from .record import record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--leader", type=int, choices=range(6), default=0)
    parser.add_argument("--policy", choices=("h1", "h2", "random"), default="h1")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    game = record(args.seed, args.leader, args.policy)
    path = args.out or Path(f"data/replays/{args.policy}-{args.seed}-{args.leader}.html")
    write_html(game, path)


if __name__ == "__main__":
    main()
