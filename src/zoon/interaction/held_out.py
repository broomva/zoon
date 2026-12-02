"""Inputs and scoring for the guarded held-out step."""

from collections.abc import Sequence

from zoon.interaction import data, registered, score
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


def comparison(row: Floats, threshold: float) -> dict[str, float | bool | score.Verdict]:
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
