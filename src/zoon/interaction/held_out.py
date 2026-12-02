"""Inputs and scoring for the guarded held-out step."""

from zoon.interaction import data
from zoon.interaction.guard import Guard


def read_groups(guard: Guard) -> list[data.Group]:
    return data.open_held_out(guard.permit())
