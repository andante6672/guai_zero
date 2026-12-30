"""H1: arrange one visible hand, then compete for the next lead."""
from dataclasses import dataclass

from guai_zero.game import Action, ComboType as C, Observation, PASS
from guai_zero.game.card_basics import RANK_ORDER_DEFAULT, Rank
from guai_zero.game.combo_generator import get_legal_actions
from guai_zero.game.hand_code import (
    HandVector, RANK_TOTAL, SUIT_COUNTS, dense_to_patch, hand_size, patch_entries, subtract,
)
from guai_zero.game.rule import COMBO_SIZE, DEFAULT_RULES, FIVE_HIERARCHY
from guai_zero.strategy.team_play import TeamView

TEN = RANK_ORDER_DEFAULT[Rank.TEN]
TWO = RANK_ORDER_DEFAULT[Rank.TWO]
SMALL = RANK_ORDER_DEFAULT[Rank.SMALL_JOKER]
BIG = RANK_ORDER_DEFAULT[Rank.BIG_JOKER]


def _strength(action):
    """Rough control tiers. Only the rules decide whether a play beats another."""
    if action.combo_type in FIVE_HIERARCHY:
        return {C.QUAD_ONE: 1, C.STRAIGHT_FLUSH: 2, C.QUINT: 3}.get(action.combo_type, 0)
    level = action.key_rank_level
    return 3 if level >= SMALL else 2 if level == TWO else int(level >= TEN)


def _cells(patch):
    for rank, packed in patch_entries(patch):
        for suit, count in enumerate(SUIT_COUNTS[packed]):
            if count:
                yield rank, suit, count


def _cost(hand, action):
    """Resource cost, including broken groups and the net change in low singles."""
    big = small = twos = points = split = loose = 0
    for rank, packed in patch_entries(action.cards):
        used = RANK_TOTAL[packed]
        before = RANK_TOTAL[hand[rank]]
        if rank == BIG:
            big = used
        elif rank == SMALL:
            small = used
        elif rank == TWO:
            twos = used
        else:
            split += used < before
            if rank >= TEN:
                points += used
            else:
                loose += int(before - used == 1) - int(before == 1)
    return big, small, twos, points, split, loose


def _plan_key(plan):
    return (len(plan), -sum(_strength(a) >= 2 for a in plan),
            -sum(a.combo_type in (C.STRAIGHT_FLUSH, C.QUINT) for a in plan))


class HandPlanner:
    """One decision's lead catalog. Its subsets cover every possible remaining hand."""

    def __init__(self, hand: HandVector, leads=None):
        self.hand = hand
        self.moves = get_legal_actions(hand) if leads is None else leads
        self.full = (1 << len(self.moves)) - 1
        self.blocked = {}
        self.by_rank = [0] * len(hand)
        self.orders = ()
        self.cache = {}
        self.hits = 0
        self.greedy_plans = 0

        # One bit per combination. For each face, index moves requiring more
        # copies than remain. Jokers occupy the low two bits of their own ranks.
        for i, move in enumerate(self.moves):
            bit = 1 << i
            for rank, suit, count in _cells(move.cards):
                self.by_rank[rank] |= bit
                blocked = self.blocked.setdefault((rank, suit), [0, 0, 0, 0])
                for n in range(count):
                    blocked[n] |= bit

    def _take(self, hand, mask, move):
        rest = subtract(hand, move.cards)
        for rank, suit, _ in _cells(move.cards):
            mask &= ~self.blocked[rank, suit][SUIT_COUNTS[rest[rank]][suit]]
        return rest, mask

    def _exact(self, hand, mask, size):
        if not size:
            return ()
        if hand in self.cache:
            self.hits += 1
            return self.cache[hand]
        patch = dense_to_patch(hand)
        whole = DEFAULT_RULES.classify(patch) if size in (1, 2, 3, 5) else None
        if whole:
            best = (Action(*whole, patch),)
        else:
            # Some group in every partition consumes the first occupied rank.
            # Actual first plays are still compared separately in choose().
            choices = mask & self.by_rank[patch[0]]
            best = None
            while choices:
                i = choices.bit_length() - 1
                choices ^= 1 << i
                move = self.moves[i]
                left = size - COMBO_SIZE[move.combo_type]
                if best and 1 + (left + 4) // 5 > len(best):
                    continue
                rest, remaining = self._take(hand, mask, move)
                plan = (move,) + self._exact(rest, remaining, left)
                if best is None or _plan_key(plan) < _plan_key(best):
                    best = plan
        self.cache[hand] = best
        return best

    def _priorities(self):
        # Bucket bitsets preserve engine order within each tier.
        small, save, strong, short = {}, {}, {}, {}
        for i, move in enumerate(self.moves):
            bit = 1 << i
            size = COMBO_SIZE[move.combo_type]
            big, joker, two, points, split, loose = _cost(self.hand, move)
            if size == 5:
                for buckets, key in ((small, (loose, split)), (save, (big + joker, two, points)),
                                     (strong, -_strength(move))):
                    buckets[key] = buckets.get(key, 0) | bit
            else:
                key = -size, big + joker
                short[key] = short.get(key, 0) | bit
        tail = [short[k] for k in sorted(short)]
        return [[b[k] for k in sorted(b)] + tail for b in (small, save, strong)]

    def _greedy(self, hand, mask, order):
        self.greedy_plans += 1
        plan = []
        for bucket in order:
            while available := mask & bucket:
                i = (available & -available).bit_length() - 1
                move = self.moves[i]
                plan.append(move)
                hand, mask = self._take(hand, mask, move)
            if not mask:
                break
        return tuple(plan)

    def plan(self, first: Action = PASS) -> tuple[Action, ...]:
        """Return a feasible partition AFTER first. Minimum length up to ten cards."""
        rest, mask = self._take(self.hand, self.full, first)
        size = hand_size(rest)
        if size <= 10:
            return self._exact(rest, mask, size)
        if not self.orders:
            self.orders = self._priorities()
        return min((self._greedy(rest, mask, order) for order in self.orders), key=_plan_key)


def clear_leader(obs: Observation) -> int:
    """Who leads if all remaining players pass, including after a finish."""
    last = obs.last_non_pass_player
    if last < 0:
        return obs.curr_player
    return next((last + i) % 6 for i in range(6) if obs.sizes[(last + i) % 6])


def _safe(obs, move):
    size = COMBO_SIZE[move.combo_type]
    if all(n < size for seat, n in enumerate(obs.sizes) if seat != obs.player):
        return True
    # At most three big jokers exist, so a five of big jokers is impossible.
    if size == 5:
        return move.combo_type == C.QUINT and move.key_rank_level == SMALL
    return move.key_rank_level == BIG


def _can_return(first, later):
    """Require a strictly intermediate level on the same lane."""
    if first.is_pass or COMBO_SIZE[first.combo_type] != COMBO_SIZE[later.combo_type]:
        return False
    if _strength(later) < 2:
        return False
    if first.combo_type == later.combo_type:
        return later.key_rank_level > first.key_rank_level + 1
    gap = FIVE_HIERARCHY[later.combo_type] - FIVE_HIERARCHY[first.combo_type]
    if gap != 1:
        return gap > 1
    # For a strong later five, the preceding type is quad-one or straight flush.
    ceiling = TWO if first.combo_type == C.QUAD_ONE else len(DEFAULT_RULES.straight_windows) - 1
    return later.key_rank_level > 0 or first.key_rank_level < ceiling


@dataclass(frozen=True, slots=True)
class Decision:
    action: Action
    alternative: Action | None
    reason: str
    remaining: tuple[Action, ...] | None
    pass_leader: int | None
    expanded: int
    cache_hits: int


def decide(obs: Observation, actions: list[Action], *, team_play: bool = False) -> Decision:
    """Use only the acting seat's observation. Higher priorities compare first."""
    if obs.player != obs.curr_player or not actions:
        raise ValueError("Expected the acting player's observation and legal actions")
    lead = obs.last_non_pass_player < 0
    leader = None if lead else clear_leader(obs)
    if len(actions) == 1:
        return Decision(actions[0], None, "forced", None, leader, 0, 0)
    n = obs.sizes[obs.player]
    winner = next((a for a in actions if COMBO_SIZE.get(a.combo_type) == n), None)
    if winner:
        return Decision(winner, next(a for a in actions if a != winner), "finish", (), leader, 0, 0)

    teammate = not lead and leader % 2 == obs.player % 2
    urgent = not lead and not teammate and obs.sizes[leader] in (1, 2, 3, 5)
    table = TeamView(obs) if team_play else None
    planner = HandPlanner(obs.hand, actions if lead else None)
    original = planner.plan() if not lead else ()
    labels = ("secure_finish", "avoid_finish", "assist", "intercept", "protect_lead",
              "block", "save_joker", "last_hand", "turns", "lane_risk", "recapture",
              "controls", "strong_fives", "resources", "weakest")
    best = second = None
    for action in actions:
        passed = action.is_pass
        plan = original if passed else planner.plan(action)
        cost = _cost(obs.hand, action)
        size = COMBO_SIZE.get(action.combo_type, 0)
        safe = not passed and _safe(obs, action)
        if table and not passed:
            safe = safe or table.unbeatable(action.combo_type, action.key_rank_level)
        strength = _strength(action)
        danger, support, block, caution = (table.priorities(action, leader, safe, strength)
                                            if table else (0, 0, 0, 0))
        last_hand = len(plan) == 1 and not passed
        # A return must beat an intervening play, not just the original lead.
        recapture = any(_can_return(action, m) for m in plan)
        spend = (not urgent and not lead and not last_hand and (cost[0] or cost[1])
                 and (size < 5 or len(plan) >= len(original)))
        _, controls, fives = _plan_key(plan)
        key = (not (safe and last_hand), danger, support, block, teammate and not passed,
               -(int(safe) * 4 + strength + int(not passed)) if urgent else 0,
               bool(spend), -strength if last_hand else 0, len(plan),
               caution, not recapture, controls, fives, cost,
               (FIVE_HIERARCHY.get(action.combo_type, 0), action.key_rank_level))
        if best is None or key < best[0]:
            second, best = best, (key, action, plan)
        elif second is None or key < second[0]:
            second = (key, action, plan)
    reason = next((name for name, x, y in zip(labels, best[0], second[0]) if x != y), "stable")
    return Decision(best[1], second[1], reason, best[2], leader,
                    len(planner.cache) + planner.greedy_plans, planner.hits)


def choose(obs: Observation, actions: list[Action], *, team_play: bool = False) -> Action:
    return decide(obs, actions, team_play=team_play).action
