"""Render the interaction result from guarded records."""

from collections.abc import Mapping, Sequence
from typing import Any

RESULT_PATH = "docs/interaction/result.md"


def verdicts(states: Sequence[dict[str, Any]]) -> dict[str, str]:
    for state in states:
        if state["status"] == "terminal":
            return {**state["payload"]["outcome"], "reason": state["reason"]}
    held = next((state["payload"] for state in states if state["step"] == "held-out"), {})
    return dict(held.get("outcome", {"H2": "no verdict", "H3": "no verdict"}))


def render_verdicts(outcome: Mapping[str, str]) -> list[str]:
    lines = ["## Verdicts", "", f"- H2: {outcome['H2']}", f"- H3: {outcome['H3']}"]
    if "reason" in outcome:
        lines.append(f"- Run ended: {outcome['reason']}")
    return lines


def render(outcome: Mapping[str, str]) -> bytes:
    return ("\n".join(["# Interaction test result", "", *render_verdicts(outcome)]) + "\n").encode()
