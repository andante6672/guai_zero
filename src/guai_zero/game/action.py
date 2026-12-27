"""Compact executable actions and the first two layers of the action scaffold."""
from dataclasses import dataclass

from .card_basics import Card, ComboType, Hand
from .hand_code import CardPatch, compress_hand, decompress_hand, dense_to_patch, patch_to_dense


@dataclass(frozen=True, slots=True)
class Action:
    combo_type: ComboType | None
    key_rank_level: int
    cards: CardPatch = b""

    @property
    def is_pass(self) -> bool:
        return self.combo_type is None

    def physical_cards(self) -> list[Card]:
        return decompress_hand(patch_to_dense(self.cards))

    @classmethod
    def from_cards(cls, cards: Hand) -> "Action":
        from .rule import DEFAULT_RULES

        patch = dense_to_patch(compress_hand(cards))
        if not patch:
            return PASS
        summary = DEFAULT_RULES.classify(patch)
        if summary is None:
            raise ValueError("Cards do not form a legal combination")
        return cls(*summary, patch)


PASS = Action(None, -1)


@dataclass(frozen=True, slots=True)
class BaseActionCatalog:
    rank_units: bytes
    straight_flush_records: bytes
