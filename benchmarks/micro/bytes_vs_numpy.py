
import gc
import statistics
import sys
import timeit

import numpy as np


# Configuration
N_RANKS = 15
N_OBJECTS = 100_000
N_ITERATIONS = 500_000
N_REPEATS = 5

rng = np.random.default_rng(42)

# Prepare identical input data for both implementations.
source = [
    rng.integers(0, 5, size=N_RANKS, dtype=np.int8)
    for _ in range(1000)
]


# --------------------------------------------------
# 1. Memory benchmark
# --------------------------------------------------

def memory_benchmark():
    bytes_objects = [bytes(arr) for arr in source[:1]] * N_OBJECTS
    numpy_objects = [
        np.array(source[i % len(source)], dtype=np.int8, copy=True)
        for i in range(N_OBJECTS)
    ]

    bytes_total = sum(sys.getsizeof(x) for x in bytes_objects)
    numpy_total = sum(sys.getsizeof(x) for x in numpy_objects)

    print("\n=== Memory ===")
    print(f"Object count: {N_OBJECTS:,}")
    print(f"Bytes:")
    print(f"  Per object : {sys.getsizeof(bytes_objects[0])} bytes")
    print(f"  Total      : {bytes_total / 1024 / 1024:.2f} MB")

    print(f"NumPy:")
    print(f"  Per object : {sys.getsizeof(numpy_objects[0])} bytes")
    print(f"  Total      : {numpy_total / 1024 / 1024:.2f} MB")

    print(f"NumPy / bytes: {numpy_total / bytes_total:.2f}x")

    del bytes_objects, numpy_objects
    gc.collect()


# --------------------------------------------------
# 2. Construction benchmark
# --------------------------------------------------

def create_bytes(arr):
    return bytes(arr)


def create_numpy(arr):
    return np.array(arr, dtype=np.int8, copy=True)


def construction_benchmark():
    print("\n=== Construction ===")

    for name, func in [
        ("bytes", create_bytes),
        ("NumPy", create_numpy),
    ]:
        def run():
            result = [
                func(source[i % len(source)])
                for i in range(N_OBJECTS)
            ]
            return result

        times = timeit.repeat(run, number=1, repeat=N_REPEATS)
        elapsed = statistics.median(times)

        print(
            f"{name:10s}: {elapsed:.4f}s "
            f"({N_OBJECTS / elapsed:,.0f} objects/sec)"
        )


# --------------------------------------------------
# 3. Query benchmark
# --------------------------------------------------

def bytes_loop(cards, n, start=0):
    result = []
    for i in range(start, len(cards)):
        if cards[i] >= n:
            result.append(i)
    return result


def numpy_query(cards, n, start=0):
    return (
        np.flatnonzero(cards[start:] >= n) + start
    ).tolist()


def query_benchmark():
    print("\n=== Query ===")

    # Pre-create both representations.
    bytes_hands = [bytes(arr) for arr in source]
    numpy_hands = source

    # Verify correctness.
    for b, a in zip(bytes_hands, numpy_hands):
        assert bytes_loop(b, 2, 3) == numpy_query(a, 2, 3)

    def run_bytes():
        for i in range(N_ITERATIONS):
            bytes_loop(bytes_hands[i % len(bytes_hands)], 2, 3)

    def run_numpy():
        for i in range(N_ITERATIONS):
            numpy_query(numpy_hands[i % len(numpy_hands)], 2, 3)

    for name, func in [
        ("Bytes loop", run_bytes),
        ("NumPy", run_numpy),
    ]:
        times = timeit.repeat(func, number=1, repeat=N_REPEATS)
        elapsed = statistics.median(times)

        print(
            f"{name:15s}: {elapsed:.4f}s "
            f"({N_ITERATIONS / elapsed:,.0f} calls/sec)"
        )

# --------------------------------------------------
# 4. State transition benchmark
# --------------------------------------------------

def bytes_transition(hand: bytes, combo: bytes) -> bytes:
    return bytes(
        h - c
        for h, c in zip(hand, combo)
    )


def numpy_transition(hand: np.ndarray, combo: np.ndarray) -> np.ndarray:
    return hand - combo


def state_transition_benchmark():
    print("\n=== State Transition ===")

    # Generate valid hands and combos.
    hands = []
    combos = []

    for _ in range(1000):
        hand = rng.integers(0, 5, size=N_RANKS, dtype=np.int8)
        combo = np.array(
            [rng.integers(0, int(count) + 1) for count in hand],
            dtype=np.int8,
        )

        hands.append(hand)
        combos.append(combo)

    bytes_hands = [bytes(x) for x in hands]
    bytes_combos = [bytes(x) for x in combos]

    # Verify correctness.
    for bh, bc, nh, nc in zip(
        bytes_hands, bytes_combos, hands, combos
    ):
        assert bytes_transition(bh, bc) == (
            nh - nc
        ).tobytes()

    def run_bytes():
        for i in range(N_ITERATIONS):
            idx = i % len(bytes_hands)
            bytes_transition(bytes_hands[idx], bytes_combos[idx])

    def run_numpy():
        for i in range(N_ITERATIONS):
            idx = i % len(hands)
            numpy_transition(hands[idx], combos[idx])

    for name, func in [
        ("Bytes", run_bytes),
        ("NumPy", run_numpy),
    ]:
        times = timeit.repeat(
            func,
            number=1,
            repeat=N_REPEATS,
        )
        elapsed = statistics.median(times)

        print(
            f"{name:10s}: {elapsed:.4f}s "
            f"({N_ITERATIONS / elapsed:,.0f} transitions/sec)"
        )


# --------------------------------------------------
# 5. Numba benchmark
# --------------------------------------------------

from numba import njit


@njit
def numba_query(cards, n, start=0):
    result = []
    for i in range(start, len(cards)):
        if cards[i] >= n:
            result.append(i)
    return result


@njit
def numba_transition(hand, combo):
    result = np.empty_like(hand)

    for i in range(len(hand)):
        result[i] = hand[i] - combo[i]

    return result


def numba_benchmark():
    print("\n=== Numba ===")

    # Prepare data
    hands = source

    combos = []
    for hand in hands:
        combo = np.array(
            [rng.integers(0, int(count) + 1) for count in hand],
            dtype=np.int8,
        )
        combos.append(combo)

    # Warm-up: trigger JIT compilation.
    # Compilation time is deliberately excluded.
    numba_query(hands[0], 2, 3)
    numba_transition(hands[0], combos[0])

    # Verify correctness
    for hand, combo in zip(hands, combos):
        assert numba_query(hand, 2, 3) == numpy_query(hand, 2, 3)
        assert np.array_equal(
            numba_transition(hand, combo),
            hand - combo,
        )

    # Query benchmark
    def run_numba_query():
        for i in range(N_ITERATIONS):
            numba_query(hands[i % len(hands)], 2, 3)

    def run_numpy_query():
        for i in range(N_ITERATIONS):
            numpy_query(hands[i % len(hands)], 2, 3)

    print("\nQuery:")

    for name, func in [
        ("NumPy", run_numpy_query),
        ("Numba", run_numba_query),
    ]:
        times = timeit.repeat(
            func,
            number=1,
            repeat=N_REPEATS,
        )
        elapsed = statistics.median(times)

        print(
            f"{name:10s}: {elapsed:.4f}s "
            f"({N_ITERATIONS / elapsed:,.0f} calls/sec)"
        )

    # State transition benchmark
    def run_numba_transition():
        for i in range(N_ITERATIONS):
            idx = i % len(hands)
            numba_transition(hands[idx], combos[idx])

    def run_numpy_transition():
        for i in range(N_ITERATIONS):
            idx = i % len(hands)
            hands[idx] - combos[idx]

    print("\nState Transition:")

    for name, func in [
        ("NumPy", run_numpy_transition),
        ("Numba", run_numba_transition),
    ]:
        times = timeit.repeat(
            func,
            number=1,
            repeat=N_REPEATS,
        )
        elapsed = statistics.median(times)

        print(
            f"{name:10s}: {elapsed:.4f}s "
            f"({N_ITERATIONS / elapsed:,.0f} transitions/sec)"
        )

if __name__ == "__main__":
    memory_benchmark()
    construction_benchmark()
    query_benchmark()
    state_transition_benchmark()
    numba_benchmark()
