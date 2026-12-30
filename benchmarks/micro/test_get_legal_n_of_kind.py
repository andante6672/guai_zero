
import timeit
import numpy as np

N_RANKS = 15
N_ITERATIONS = 1_000_000

# 模拟一手牌的 counting array
rng = np.random.default_rng(42)
hands = rng.integers(0, 5, size=(1000, N_RANKS), dtype=np.int8)

RANK_INDICES = np.arange(N_RANKS)


def python_loop(hand, n_kind, min_rank_order=-1):
    return [
        i
        for i in range(min_rank_order + 1, len(hand))
        if hand[i] >= n_kind
    ]


def numpy_version(hand, n_kind, min_rank_order=-1):
    return np.flatnonzero(
        (hand >= n_kind) &
        (RANK_INDICES > min_rank_order)
    ).tolist()


# def numpy_optimized(hand, n_kind, min_rank_order=-1):
#     return np.flatnonzero(hand[min_rank_order + 1:] >= n_kind).tolist_with_offset(min_rank_order + 1)


# 修正后的 optimized 实现
def numpy_optimized(hand, n_kind, min_rank_order=-1):
    offset = min_rank_order + 1
    return (np.flatnonzero(hand[offset:] >= n_kind) + offset).tolist()


def benchmark(func, name):
    def run():
        for i in range(N_ITERATIONS):
            hand = hands[i % len(hands)]
            func(hand, 2, 3)

    elapsed = timeit.timeit(run, number=1)

    print(f"{name:20s}: {elapsed:.4f}s "
          f"({N_ITERATIONS / elapsed:,.0f} calls/sec)")


if __name__ == "__main__":
    benchmark(python_loop, "Python loop")
    benchmark(numpy_version, "NumPy")
    benchmark(numpy_optimized, "NumPy optimized")
