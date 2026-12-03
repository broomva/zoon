"""Describe a group and the rules it plays under."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from fractions import Fraction
from math import isfinite
from typing import Any, cast

from zoon.interaction.games import GAMES, Game

ENDOWMENTS = frozenset(e for game in GAMES.values() for e in game.endowments)
KINDS = {"zoon", "alone", "free-rider", "cooperator"}


def fixed_band(kind: str) -> int:
    label, _, value = kind.partition(":")
    try:
        share = Fraction(value)
    except (ValueError, ZeroDivisionError):
        share = Fraction(-1)
    if label != "fixed" or not 0 <= share <= 1:
        raise ValueError(
            f"Unknown seat kind {kind!r}. Use zoon, alone, free-rider, cooperator "
            "or fixed:<share between 0 and 1>."
        )
    if share in (0, 1):
        return int(share) * 4
    return 1 if share <= Fraction(1, 3) else 2 if share <= Fraction(2, 3) else 3


@dataclass(frozen=True)
class Scenario:
    game: str | None = None
    endowments: tuple[int, ...] = ()
    productivities: tuple[float, ...] = ()
    seats: tuple[str, ...] = ()
    observe: bool = True
    groups: int = 500
    seed: int = 20261203
    name: str = ""

    def __post_init__(self) -> None:
        for key in ("endowments", "productivities", "seats"):
            values: object = getattr(self, key)
            if not isinstance(values, (list, tuple)):
                raise ValueError(f"{key} must be an array")
            object.__setattr__(self, key, tuple(cast(Sequence[object], values)))
        if self.game is None and not (self.endowments or self.productivities):
            object.__setattr__(self, "game", "4-FE")
        game = self.rules()
        if self.seats and len(self.seats) != game.size:
            raise ValueError(f"Provide one seat kind for each of the {game.size} seats.")
        for kind in self.seats:
            if type(kind) is not str:
                raise ValueError("Seat kinds must be strings.")
            if kind not in KINDS:
                fixed_band(kind)
        if type(self.groups) is not int or self.groups < 1:
            raise ValueError("Groups must be a positive integer.")
        if type(self.seed) is not int or self.seed < 0:
            raise ValueError("Seed must be a non-negative integer.")
        if type(self.observe) is not bool or type(self.name) is not str:
            raise ValueError("Observe must be true or false, and name must be a string.")

    def rules(self) -> Game:
        if self.game is not None:
            if type(self.game) is not str or self.game not in GAMES:
                raise ValueError(f"Unknown game {self.game!r}. Use games to list the presets.")
            if self.endowments or self.productivities:
                raise ValueError("Choose a preset or supply custom endowments and productivities.")
            return GAMES[self.game]
        if len(self.endowments) not in (2, 4):
            raise ValueError("The fitted persons support groups of two or four seats.")
        if any(type(e) is not int or e not in ENDOWMENTS for e in self.endowments):
            raise ValueError("The amount table supports endowments of 12, 24 and 36 points.")
        if len(self.productivities) != len(self.endowments) or any(
            type(p) not in (int, float) or not isfinite(p) or p <= 0 for p in self.productivities
        ):
            raise ValueError("Provide one finite, positive productivity per seat.")
        return Game(
            "custom",
            "custom",
            self.endowments,
            tuple(Fraction(str(p)) for p in self.productivities),
        )

    @property
    def label(self) -> str:
        return self.name or self.game or "Custom game"

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2, allow_nan=False)

    @classmethod
    def from_json(cls, source: str) -> Scenario:
        document: object = json.loads(source)
        if not isinstance(document, dict):
            raise ValueError("A scenario must be a JSON object.")
        try:
            return cls(**cast(dict[str, Any], document))
        except TypeError as error:
            raise ValueError(str(error)) from error
