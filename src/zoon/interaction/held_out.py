"""Inputs and scoring for the guarded held-out step."""

from collections.abc import Sequence
from typing import TypedDict

import numpy as np

from zoon.interaction import data, decisions, prompted, registered, score, simulation
from zoon.interaction.games import GAMES
from zoon.interaction.guard import Guard
from zoon.interaction.measure import Floats


def read_groups(guard: Guard) -> list[data.Group]:
    return data.open_held_out(guard.permit())


def coded_scores(guard: Guard, groups: Sequence[data.Group]) -> dict[str, score.Decisions]:
    directory = guard.root / "interaction"
    laws = registered.read_fitted(directory / "fitted.json", directory / "data-manifest.json")
    return {arm: score.coded(law, groups) for arm, law in laws.items()}


def h2_difference(
    groups: Sequence[data.Group],
    candidate: score.Decisions,
    other: score.Decisions,
    *,
    candidate_floor: float = score.SCORING_FLOOR,
    other_floor: float = score.SCORING_FLOOR,
) -> Floats:
    differences = candidate.logs(candidate_floor) - other.logs(other_floor)
    means = score.group_means(differences[:, None], candidate.group, groups)
    return score.h2_interval(means, groups).table()[0]


class Comparison(TypedDict):
    estimate: float
    lower: float
    upper: float
    threshold: float
    estimate_passes: bool
    lower_passes: bool
    verdict: score.Verdict


def comparison(row: Floats, threshold: float) -> Comparison:
    estimate, lower, upper = map(float, row)
    return {
        "estimate": estimate,
        "lower": lower,
        "upper": upper,
        "threshold": threshold,
        "estimate_passes": estimate >= threshold,
        "lower_passes": lower > 0,
        "verdict": score.comparison_verdict(estimate, lower, threshold),
    }


def prompted_scores(
    groups: Sequence[data.Group],
    observed: score.Decisions,
    session: decisions.Session,
    recalibration: prompted.Recalibration,
) -> score.Decisions:
    requests = [
        simulation.decision_request(prompted.training_view(group, seat, round_number))
        for group in groups
        for round_number in range(1, len(group.rounds) + 1)
        for seat in range(GAMES[group.cell].size)
    ]
    responses = session.ask_many(requests)
    used = np.array([[reply.probabilities[a] for a in prompted.ANSWERS] for reply in responses])
    score.finite(used)
    return score.Decisions(observed.group, observed.chosen, recalibration.apply(used))
