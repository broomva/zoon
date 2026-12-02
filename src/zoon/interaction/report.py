"""Render the interaction result from guarded records."""

import json
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from zoon.interaction import decisions, kernel, prompted, simulation
from zoon.interaction.games import GAMES
from zoon.pilot import clients

RESULT_PATH = "docs/interaction/result.md"


def verdicts(states: Sequence[dict[str, Any]]) -> dict[str, str]:
    for state in states:
        if state["status"] == "terminal":
            return {**state["payload"]["outcome"], "reason": state["reason"]}
    held = next((state["payload"] for state in states if state["step"] == "held-out"), {})
    return dict(held.get("outcome", {"H2": "no verdict", "H3": "no verdict"}))


def render_verdicts(outcome: Mapping[str, str]) -> list[str]:
    lines = ["## Verdicts", "", f"- H2: {outcome['H2']}", f"- H3: {outcome['H3']}"]
    if "H3 replay" in outcome:
        lines.append(f"- H3 replay: {outcome['H3 replay']}")
    if "reason" in outcome:
        lines.append(f"- Run ended: {outcome['reason']}")
    return lines


def render(outcome: Mapping[str, str], replay: Mapping[str, str]) -> bytes:
    lines = ["# Interaction test result", "", *render_verdicts(outcome)]
    if replay:
        lines.extend(["", "## Replay", ""])
        lines.extend(f"- {check}: {status}" for check, status in sorted(replay.items()))
    return ("\n".join(lines) + "\n").encode()


def prompted_matches(
    game: kernel.Run,
    recalibration: prompted.Recalibration,
    entries: Mapping[str, clients.Entry],
) -> bool:
    """Check each kernel intent against the exact request sent in its simulated history."""
    header = json.loads(game.log[0])
    rules = GAMES[header["cell"]]
    history: list[kernel.Observation] = []
    intents = (row for line in game.log if (row := json.loads(line))["kind"] == "intent")
    matches = True
    for points in game.rounds:
        for seat in range(rules.size):
            intent = next(intents)
            view = kernel.View(rules, seat, tuple(history))
            key = decisions.request_key(simulation.decision_request(view))
            entry = entries.get(key)
            if entry is None:
                matches = False
                continue
            used = np.array([entry.response.probabilities[answer] for answer in prompted.ANSWERS])
            expected = recalibration.apply(used)
            if not np.allclose(intent["returned"], expected, rtol=0, atol=1e-12):
                matches = False
        history.append(kernel.Observation(tuple(enumerate(points)), kernel.balance(rules, points)))
    return matches
