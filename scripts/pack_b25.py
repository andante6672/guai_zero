"""Package the B2.5 benchmark with its three frozen models and source metadata."""
from pathlib import Path

from pack_b24 import bundle, inputs, portable_code


if __name__ == "__main__":
    files = inputs() + portable_code()
    files += [Path("scripts/run_b25.cmd"), Path("scripts/run_b25_4070.cmd"),
              Path("docs/b25-throughput.md")]
    bundle("b25-portable.zip", files, "B25-SHA256.txt")
