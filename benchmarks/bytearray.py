
"""
benchmark_hand_vector.py

Compare list[int] and bytearray as intermediate counting containers.
"""

import random
import sys
import time
from statistics import mean


N_RANKS = 15
HAND_SIZE = 20
N_HANDS = 10_000
REPEATS = 5


def list_to_vector(hand: list[int]) -> bytes:
    counts = [0] * N_RANKS

    for rank_level in hand:
        counts[rank_level] += 1

    return bytes(counts)


def bytearray_to_vector(hand: list[int]) -> bytes:
    counts = bytearray(N_RANKS)

    for rank_level in hand:
        counts[rank_level] += 1

    return bytes(counts)


def benchmark(func, hands):
    # Warm-up
    for hand in hands[:100]:
        func(hand)

    times = []

    for _ in range(REPEATS):
        start = time.perf_counter()

        results = [func(hand) for hand in hands]

        elapsed = time.perf_counter() - start
        times.append(elapsed)

    # Keep results alive until after timing.
    assert len(results) == len(hands)

    return mean(times)


def memory_test():
    list_counts = [0] * N_RANKS
    bytearray_counts = bytearray(N_RANKS)
    final_bytes = bytes(N_RANKS)

    # List shallow size + sizes of its integer elements.
    list_shallow = sys.getsizeof(list_counts)
    list_deep = list_shallow + sum(
        sys.getsizeof(x) for x in list_counts
    )

    print("\n=== Memory per object ===")
    print(f"list shallow : {list_shallow} bytes")
    print(f"list deep    : {list_deep} bytes")
    print(f"bytearray    : {sys.getsizeof(bytearray_counts)} bytes")
    print(f"bytes        : {sys.getsizeof(final_bytes)} bytes")


def main():
    random.seed(42)

    # Pre-generate hands so random generation is not included in timing.
    hands = [
        [random.randrange(N_RANKS) for _ in range(HAND_SIZE)]
        for _ in range(N_HANDS)
    ]

    # Verify correctness.
    for hand in hands[:100]:
        assert list_to_vector(hand) == bytearray_to_vector(hand)

    list_time = benchmark(list_to_vector, hands)
    bytearray_time = benchmark(bytearray_to_vector, hands)

    print("=== Performance ===")
    print(f"Hands       : {N_HANDS:,}")
    print(f"Cards/hand  : {HAND_SIZE}")
    print(f"Rank count  : {N_RANKS}")
    print(f"Repeats     : {REPEATS}")
    print()

    print(
        f"list      : {list_time:.4f}s "
        f"({N_HANDS / list_time:,.0f} hands/sec)"
    )
    print(
        f"bytearray : {bytearray_time:.4f}s "
        f"({N_HANDS / bytearray_time:,.0f} hands/sec)"
    )
    print(f"Speed ratio (list / bytearray): "
          f"{list_time / bytearray_time:.2f}x")

    memory_test()


if __name__ == "__main__":
    main()
