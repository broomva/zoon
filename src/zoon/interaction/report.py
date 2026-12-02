"""Render the interaction result from guarded records."""

from collections.abc import Sequence
from typing import Any


def verdicts(states: Sequence[dict[str, Any]]) -> dict[str, str]:
    for state in states:
        if state["status"] == "terminal":
            return {**state["payload"]["outcome"], "reason": state["reason"]}
    held = next((state["payload"] for state in states if state["step"] == "held-out"), {})
    return dict(held.get("outcome", {"H2": "no verdict", "H3": "no verdict"}))
