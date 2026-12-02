"""Render the interaction result from guarded records."""

import json
from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any

import numpy as np

from zoon.interaction import decisions, kernel, person, prompted, score, simulation
from zoon.interaction.games import GAMES
from zoon.interaction.measure import Floats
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


def render(
    outcome: Mapping[str, str], replay: Mapping[str, str], null: Mapping[str, bool]
) -> bytes:
    lines = ["# Interaction test result", "", *render_verdicts(outcome)]
    if replay:
        lines.extend(["", "## Replay", ""])
        lines.extend(f"- {check}: {status}" for check, status in sorted(replay.items()))
    lines.extend(["", "## Null-interaction checks", ""])
    lines.extend(f"- {check}: {'passed' if passed else 'failed'}" for check, passed in null.items())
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
    records = iter(intents(game))
    matches = True
    for points in game.rounds:
        for seat in range(rules.size):
            intent = next(records)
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


def intents(run: kernel.Run) -> list[dict[str, Any]]:
    return [row for line in run.log if (row := json.loads(line))["kind"] == "intent"]


def null_checks(law: person.Person, amounts: kernel.Amounts) -> dict[str, bool]:
    numbers = law.numbers.copy()
    others = 2 * law.candidate.phase_size + law.candidate.features.index("others")
    numbers[others] = 0
    zero_weight = replace(law, numbers=numbers)
    equal_choices = True
    equal_probabilities = True
    for cell, game in sorted(GAMES.items()):
        for n in range(score.SIMULATED_GROUPS):
            group = f"{score.SIMULATION_PREFIX}|{cell}|{n}"
            choices = [
                [
                    (row["band"], row["points"])
                    for row in intents(
                        kernel.play(
                            game,
                            [kernel.Coded(zero_weight) for _ in range(game.size)],
                            amounts,
                            score.SEED,
                            group,
                            open_channel=opened,
                        )
                    )
                ]
                for opened in (True, False)
            ]
            equal_choices &= choices[0] == choices[1]

        def zero(_: kernel.View) -> Floats:
            return np.array([1.0, 0, 0, 0, 0])

        def full(_: kernel.View) -> Floats:
            return np.array([0, 0, 0, 0, 1.0])

        for seat in range(game.size):
            probabilities = [
                [
                    row["returned"]
                    for row in intents(
                        kernel.play(
                            game,
                            [kernel.Coded(law) if s == seat else other for s in range(game.size)],
                            amounts,
                            score.SEED,
                            f"{score.SIMULATION_PREFIX}|{cell}|0",
                            open_channel=False,
                        )
                    )
                    if row["seat"] == seat
                ]
                for other in (zero, full)
            ]
            equal_probabilities &= probabilities[0] == probabilities[1]
    return {
        "Zero others' weight preserves bands and points": equal_choices,
        "Replacing peers' play preserves closed-channel probabilities": equal_probabilities,
    }
