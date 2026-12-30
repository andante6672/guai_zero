"""H2: public evidence about seats, and private deductions from one's own hand."""
from dataclasses import dataclass

from guai_zero.game import Action, ComboType as C, Observation
from guai_zero.game.card_basics import N_RANKS_NO_JOKERS
from guai_zero.game.combo_generator import get_legal_actions
from guai_zero.game.hand_code import HandVector, dense_to_patch, rank_counts, subtract
from guai_zero.game.rule import COMBO_SIZE, DEFAULT_RULES

_DECK = bytes([255] * N_RANKS_NO_JOKERS + [3, 3])
_ROUTES = {6: (1, 5), 7: (2, 5), 8: (3, 5), 10: (5,)}


@dataclass(frozen=True, slots=True)
class SeatRead:
    played: HandVector
    lead: int
    control: int
    passes: int


def read_history(obs: Observation):
    """Keep only the latest route evidence. A pass does not imply missing cards."""
    seen = [bytearray(15) for _ in range(6)]
    sizes = [27] * 6
    leads, controls, passes = [0] * 6, [0] * 6, [0] * 6
    last, count = -1, 0
    for seat, move in obs.history:
        if move.is_pass:
            passes[seat] += 1
            count += 1
            if last >= 0 and count == sum(n > 0 for n in sizes) - int(sizes[last] > 0):
                last = -1
            continue
        for rank, packed in zip(move.cards[::2], move.cards[1::2]):
            seen[seat][rank] += packed
        size = COMBO_SIZE[move.combo_type]
        sizes[seat] -= size
        if last == -1:
            leads[seat] = size
        elif leads[seat] != size:
            leads[seat] = 0
        strong = (move.key_rank_level >= 12 if size < 5
                  else move.combo_type in (C.QUAD_ONE, C.STRAIGHT_FLUSH, C.QUINT))
        controls[seat] = size if strong else 0
        last, count = seat, 0
    complete = tuple(sizes) == obs.sizes
    reads = tuple(SeatRead(bytes(seen[s]), leads[s] if complete else 0, controls[s], passes[s])
                  for s in range(6))
    # Never prove an absence from a partial endgame transcript.
    outside = None
    if complete:
        outside = subtract(_DECK, dense_to_patch(obs.hand))
        for record in reads:
            outside = subtract(outside, dense_to_patch(record.played))
    return reads, outside


def _ceiling(outside, size):
    counts = rank_counts(outside)
    wild = sum(counts[-2:])
    if counts[-1] >= size:
        return 14
    if wild >= size:
        return 13
    return max((i for i, n in enumerate(counts[:-2]) if n and n + wild >= size), default=-1)


class TeamView:
    """Seat priorities depend on public evidence, never on the other five hands."""

    def __init__(self, obs: Observation):
        self.obs = obs
        self.seats, self.outside = read_history(obs)
        self.ceiling = {n: _ceiling(self.outside, n) for n in (1, 2, 3, 5)} if self.outside else {}
        self.five = None
        self.active = tuple((obs.player + i) % 6 for i in range(1, 6)
                            if obs.sizes[(obs.player + i) % 6])
        self.foes = tuple(i for i in self.active if i % 2 != obs.player % 2)
        self.defending = bool(obs.finish_order and obs.finish_order[0] % 2 != obs.player % 2)
        self.target = max(self.foes, key=self.threat, default=None)

    def threat(self, seat):
        n = self.obs.sizes[seat]
        record = self.seats[seat]
        if n == 1:
            return 4
        if n in (2, 3, 5):
            return 3 if n in (record.control, record.lead) or n == 5 else 2
        if record.control in _ROUTES.get(n, ()):
            return 1
        return 0

    def unbeatable(self, combo, level):
        """The union of outside cards gives only an upper bound on any one hand."""
        if self.outside is None:
            return False
        size = COMBO_SIZE[combo]
        if size < 5 or combo == C.QUINT:
            return self.ceiling[size] <= level
        if self.ceiling[5] >= 0 or sum(self.obs.sizes[s] for s in self.active) > 12:
            return False
        if self.five is None:
            self.five = [(m.combo_type, m.key_rank_level) for m in get_legal_actions(self.outside)
                         if COMBO_SIZE[m.combo_type] == 5]
        return not any(DEFAULT_RULES.beats(t, k, combo, level) for t, k in self.five)

    def priorities(self, action: Action, pass_leader, secure, strength):
        """Lower is better. Compare immediate risks, then support, then softer evidence."""
        obs = self.obs
        passed = action.is_pass
        if passed:
            combo, level = obs.last_combo_type, obs.last_key_rank_level
            # Only the seats left in this round can still respond to the table.
            remaining = len(self.active) - obs.n_passes - int(obs.sizes[obs.last_non_pass_player] > 0)
            upcoming = self.active[:remaining]
            secure = self.unbeatable(combo, level)
        else:
            combo, level = action.combo_type, action.key_rank_level
            upcoming = self.active
        size = COMBO_SIZE[combo]
        danger = support = caution = 0
        if passed and pass_leader in self.foes:
            danger = int(obs.sizes[pass_leader] == 1)
            caution = self.threat(pass_leader)
        if not secure:
            # First likely finisher on this lane gets the opportunity first.
            for seat in upcoming:
                if obs.sizes[seat] != size:
                    continue
                signal = self.threat(seat)
                if seat in self.foes:
                    danger = max(danger, int(size == 1))
                    caution = max(caution, signal)
                elif signal >= 3 and (level < 7 if size < 5 else combo == C.STRAIGHT):
                    support = -1
                break
        if self.target is not None and not secure and not passed:
            record = self.seats[self.target]
            if record.control == size and self.threat(self.target):
                caution += 1
            if self.defending and len(self.foes) == 1 and record.lead == size:
                caution += 1
        # In a race for first place, contest a strong takeover that leaves a route.
        intercept = (not obs.finish_order and self.target is not None
                     and obs.last_non_pass_player == self.target
                     and self.seats[self.target].control and self.threat(self.target))
        block = -(4 if secure and not passed else strength) if intercept else 0
        return danger, support, block, caution
