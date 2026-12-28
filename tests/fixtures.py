from guai_zero.game import Action, Card, GameEngine, GameState, Rank, Suit

SUITS = dict(zip("SHDC", Suit))


def cards(names: str) -> list[Card]:
    return [Card(Rank(name)) if name in ("SJ", "BJ") else Card(Rank(name[1:]), SUITS[name[0]])
            for name in names.split()]


def last_card_state(engine: GameEngine) -> GameState:
    return engine.from_hands(
        [cards(hand) for hand in ("BJ", "S4", "", "H8", "", "DA")],
        finish_order=(2, 4), last_player=5, last_action=Action.from_cards(cards("SA")),
    )
