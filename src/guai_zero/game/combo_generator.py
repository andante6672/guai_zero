"""Enumerate exact legal actions from the sparse rank and suit-window scaffold."""
from functools import lru_cache
from itertools import combinations, product

from .action import Action, BaseActionCatalog, PASS
from .card_basics import N_RANKS_NO_JOKERS, ComboType, Suit
from .hand_code import HandVector, SUIT_COUNTS, SUIT_INCREMENT, dense_count2sparse, patch_entries
from .rule import COMBO_SIZE, DEFAULT_RULES, FIVE_HIERARCHY, DGLZRule

# Physical card IDs use the existing DECK54 order.
ORDINARY_CARDS = N_RANKS_NO_JOKERS * 4
CARD_FIELDS = (*((rank, increment) for rank in range(N_RANKS_NO_JOKERS)
                 for increment in SUIT_INCREMENT),
               (N_RANKS_NO_JOKERS, 1), (N_RANKS_NO_JOKERS + 1, 1))


def build_catalog(hand: HandVector, rules: DGLZRule = DEFAULT_RULES) -> BaseActionCatalog:
    suit_masks = [0] * 4
    for rank, packed in enumerate(hand[:N_RANKS_NO_JOKERS]):
        for suit, count in enumerate(SUIT_COUNTS[packed]):
            if count:
                suit_masks[suit] |= 1 << rank
    jokers = sum(hand[-2:])
    records = bytes((suit << 6) | window
                    for suit, mask in enumerate(suit_masks)
                    for window, required in enumerate(rules.straight_masks)
                    if (required & ~mask).bit_count() <= jokers)
    return BaseActionCatalog(dense_count2sparse(hand, rules.straight_windows), records)


def _patch(card_ids: bytes) -> bytes:
    packed = bytearray()
    for card_id in card_ids:
        rank, increment = CARD_FIELDS[card_id]
        if packed and packed[-2] == rank:
            packed[-1] += increment
        else:
            packed.extend((rank, increment))
    return bytes(packed)


@lru_cache(maxsize=65536)
def _default_action(physical: bytes):
    """Cache only immutable, hand-independent classifications, never legality or order."""
    patch = _patch(physical)
    summary = DEFAULT_RULES.classify(patch)
    return Action(*summary, patch) if summary is not None else None


def get_legal_actions(
    hand: HandVector, target: ComboType | None = None, target_level: int = -1,
    rules: DGLZRule = DEFAULT_RULES, *, cache_actions: bool = False,
) -> list[Action]:
    sizes = (1, 2, 3, 5) if target is None else (COMBO_SIZE[target],)
    if 5 in sizes:
        catalog = build_catalog(hand, rules)
    else:
        catalog = BaseActionCatalog(dense_count2sparse(hand, rules.straight_windows), b"")
    capacities = {unit >> 4: (unit >> 1) & 7 for unit in catalog.rank_units
                  if unit >> 4 < N_RANKS_NO_JOKERS}
    ranks = tuple(capacities)
    rank_cards = {rank: tuple(rank * 4 + suit for suit, count in enumerate(SUIT_COUNTS[hand[rank]])
                              for _ in range(count)) for rank in ranks}
    # Duplicates from different decks are indistinguishable.
    groups = {rank: [set(combinations(cards, n))
                     for n in range(min(max(sizes), capacities[rank]) + 1)]
              for rank, cards in rank_cards.items()}
    joker_cards = (ORDINARY_CARDS,) * hand[-2] + (ORDINARY_CARDS + 1,) * hand[-1]
    joker_groups = [set(combinations(joker_cards, n)) for n in range(min(len(joker_cards), max(sizes)) + 1)]
    seen: set[bytes] = set()
    actions = []

    def add(candidate: tuple[int, ...]) -> None:
        physical = bytes(sorted(candidate))
        if physical in seen:
            return
        seen.add(physical)
        if cache_actions and rules is DEFAULT_RULES:
            move = _default_action(physical)
            if move is not None and rules.beats(move.combo_type, move.key_rank_level, target, target_level):
                actions.append(move)
            return
        patch = _patch(physical)
        summary = rules.classify(patch)
        if summary is not None and rules.beats(*summary, target, target_level):
            actions.append(Action(*summary, patch))

    natural_centers = {unit >> 4 for unit in catalog.rank_units if unit & 1}
    suit_cards = tuple(tuple(card for cards in rank_cards.values() for card in cards if card % 4 == suit.value)
                       for suit in Suit) if 5 in sizes else ()
    for size in sizes:
        for n_jokers, joker_options in enumerate(joker_groups[:size + 1]):
            needed = size - n_jokers
            if not needed:
                for jokers in joker_options:
                    add(jokers)
                continue

            # Tier A: same-rank cores. A solo joker only appears in the all-joker path.
            for rank in ranks:
                if needed <= capacities[rank]:
                    for cards, jokers in product(groups[rank][needed], joker_options):
                        add(cards + jokers)
            if size != 5:
                continue

            # Tier C: five-card rank composites use at most two natural ranks.
            if target != ComboType.STRAIGHT_FLUSH and target != ComboType.QUINT:
                for first, second in combinations(ranks, 2):
                    minimum = max(1, needed - capacities[second])
                    maximum = min(needed - 1, capacities[first])
                    for take in range(minimum, maximum + 1):
                        for left, right, jokers in product(
                            groups[first][take], groups[second][needed - take], joker_options,
                        ):
                            add(left + right + jokers)
            # Ordinary flush and mixed straight only need to be enumerated if their
            # own type can follow. Higher-type realizations have their own generators.
            if target is None or FIVE_HIERARCHY[target] <= FIVE_HIERARCHY[ComboType.FLUSH]:
                for cards in suit_cards:
                    for selection, jokers in product(set(combinations(cards, needed)), joker_options):
                        add(selection + jokers)
            if target is None or target == ComboType.STRAIGHT:
                for window in rules.straight_windows:
                    if not n_jokers and window[2] not in natural_centers:
                        continue
                    available = [rank for rank in window if rank in rank_cards]
                    for selected in combinations(available, needed):
                        for cards in product(*(set(rank_cards[rank]) for rank in selected)):
                            if len({card % 4 for card in cards}) > 1:
                                for jokers in joker_options:
                                    add(cards + jokers)
            # Tier B: explicit suit/window templates, including intentional joker use.
            if target != ComboType.QUINT:
                for record in catalog.straight_flush_records:
                    suit, window_id = record >> 6, record & 63
                    available = [rank * 4 + suit for rank in rules.straight_windows[window_id]
                                 if SUIT_COUNTS[hand[rank]][suit]]
                    for cards, jokers in product(combinations(available, needed), joker_options):
                        add(cards + jokers)

    natural_flushes = [(record >> 6, rules.straight_windows[record & 63])
                       for record in catalog.straight_flush_records
                       if all(SUIT_COUNTS[hand[rank]][record >> 6]
                              for rank in rules.straight_windows[record & 63])]

    def order(action: Action) -> tuple[int, int, int, bytes]:
        lost = 0
        if natural_flushes and action.combo_type == ComboType.STRAIGHT:
            emptied = {(rank, suit) for rank, packed in patch_entries(action.cards)
                       if rank < N_RANKS_NO_JOKERS
                       for suit, count in enumerate(SUIT_COUNTS[packed])
                       if count and count == SUIT_COUNTS[hand[rank]][suit]}
            lost = sum(any((rank, suit) in emptied for rank in window)
                       for suit, window in natural_flushes)
        return FIVE_HIERARCHY.get(action.combo_type, -1), action.key_rank_level, lost, action.cards

    actions.sort(key=order)
    if target is not None:
        actions.append(PASS)
    return actions
