from guai_zero.encoder.counting import CountingEncoder
from . import card_basics

import numpy as np


def get_legal_n_of_kind(hand: np.ndarray, n_kind: int, min_rank_order:int=-1) -> list[np.ndarray]:
    """返回手牌中所有合法的 n-of-a-kind 的 key_rank 列表。"""
    pass

def get_legal_many_of_kind(hand: np.ndarray, n_kind_ls: list[int], min_rank_order:int=-1) -> list[np.ndarray]:
    """返回手牌中所有合法的 many-of-a-kind 的 key_rank 列表。"""
    pass
        


