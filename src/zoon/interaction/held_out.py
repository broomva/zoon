"""Inputs and scoring for the guarded held-out step."""

import json
from collections.abc import Callable, Mapping, Sequence
from pathlib import PurePosixPath
from typing import Any, TypedDict

import numpy as np

from zoon.interaction import (
    chat,
    compare,
    data,
    decisions,
    kernel,
    measure,
    prompted,
    registered,
    score,
    simulation,
)
from zoon.interaction.games import GAMES
from zoon.interaction.guard import Guard, digest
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
    score.finite(np.array([estimate, lower, threshold]))
    estimate_passes = estimate >= threshold
    lower_passes = lower > 0
    return {
        "estimate": estimate,
        "lower": lower,
        "upper": upper,
        "threshold": threshold,
        "estimate_passes": estimate_passes,
        "lower_passes": lower_passes,
        "verdict": "passed" if estimate_passes and lower_passes else "failed",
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


class ReplayFault(ValueError):
    """A guarded band log matched its digest but could not be replayed."""


def ensemble(
    names: Sequence[str], rebuild: Callable[[str, str, int], kernel.Run]
) -> dict[str, Floats]:
    def summarize(name: str, cell: str, number: int) -> Floats:
        return compare.summaries(rebuild(name, cell, number).rounds, GAMES[cell])

    return _ensemble(names, summarize)


def _ensemble(
    names: Sequence[str], summarize: Callable[[str, str, int], Floats]
) -> dict[str, Floats]:
    rows: dict[str, dict[int, Floats]] = {cell: {} for cell in GAMES}
    for name in names:
        path = PurePosixPath(name)
        cell, number = path.parent.name, int(path.stem)
        if cell not in GAMES or number in rows[cell] or not 0 <= number < score.SIMULATED_GROUPS:
            raise ValueError("invalid simulated group number or game")
        rows[cell][number] = summarize(name, cell, number)
    result = {cell: np.array([values[n] for n in sorted(values)]) for cell, values in rows.items()}
    score.validate_ensemble(result)
    return result


def band_ensembles(
    store: simulation.Store, payload: dict[str, Any]
) -> dict[str, dict[str, Floats]]:
    def replay_summary(name: str, cell: str, number: int) -> Floats:
        raw = store.read(name, payload["digests"][name])
        try:
            run = kernel.replay(raw)
        except (ValueError, LookupError, TypeError, ArithmeticError):
            raise ReplayFault("guarded game log could not be replayed") from None
        header = json.loads(run.log[0])
        if (
            header["cell"] != cell
            or header["group"] != f"{score.SIMULATION_PREFIX}|{cell}|{number}"
        ):
            raise ReplayFault("guarded game log belongs to a different slot")
        try:
            return compare.summaries(run.rounds, GAMES[cell])
        except Exception as error:
            raise ReplayFault("guarded game log could not be summarized") from error

    arms: dict[str, dict[str, Floats]] = {}
    for arm in ("zoon", "alone", "prompted"):
        try:
            arms[arm] = _ensemble(payload["simulations"][arm], replay_summary)
        except ReplayFault:
            continue
    return arms


def chat_ensemble(
    transcript: chat.Transcript, record: Mapping[str, Any], logs: Mapping[str, str]
) -> dict[str, Floats]:
    verified = chat.replay_transcript(transcript, record["digest"])
    if len(transcript.entries) + 1 != record["lines"]:
        raise chat.Unusable(chat.Cause.REPLAY)

    def rebuild(name: str, cell: str, number: int) -> kernel.Run:
        group = f"{score.SIMULATION_PREFIX}|{cell}|{number}"
        run = chat.rebuild(GAMES[cell], group, verified)
        if digest(run.bytes) != logs[name]:
            raise chat.Unusable(chat.Cause.REPLAY)
        return run

    return ensemble(tuple(logs), rebuild)


def h3_comparisons(
    groups: Sequence[data.Group], arms: Mapping[str, Mapping[str, Floats]]
) -> tuple[dict[str, Comparison], dict[str, dict[str, list[float]]], list[float] | None]:
    if "zoon" not in arms:
        return {}, {}, None
    intervals = score.h3_interval(groups, arms)
    comparisons: dict[str, Comparison] = {}
    summaries: dict[str, dict[str, list[float]]] = {}
    chat_comparison: list[float] | None = None
    for arm, interval in intervals.items():
        if arm == "zoon":
            continue
        composite, *rows = score.difference(interval, intervals["zoon"]).table()
        if arm == "chat":
            chat_comparison = composite.tolist()
        else:
            comparisons[arm] = comparison(composite, score.H3_THRESHOLD)
        summaries[arm] = {
            name: row.tolist() for name, row in zip(compare.SUMMARIES, rows, strict=True)
        }
    return comparisons, summaries, chat_comparison


def coverage(
    groups: Sequence[data.Group], arms: Mapping[str, Mapping[str, Floats]]
) -> dict[str, dict[str, float]]:
    observed = score.observed(groups)
    for cell, human in observed.items():
        score.validate_summaries(human, cell)
    results: dict[str, dict[str, float]] = {}
    for arm, simulations in arms.items():
        covered: list[Floats] = []
        for cell, human in observed.items():
            simulated = simulations[cell]
            score.validate_summaries(simulated, cell)
            covered.append(compare.coverage(human, simulated))
        means = np.nanmean(np.concatenate(covered), axis=0)
        score.finite(means)
        results[arm] = dict(zip(compare.SUMMARIES, map(float, means), strict=True))
    return results


def game_left_out(
    guard: Guard, groups: Sequence[data.Group], coded: Mapping[str, score.Decisions]
) -> dict[str, dict[str, float]]:
    training = data.load(
        guard.root / "data" / "groups" / "training.json",
        manifest=guard.root / "interaction" / "data-manifest.json",
    )
    primary_difference = coded["zoon"].logs() - coded["alone"].logs()
    results: dict[str, dict[str, float]] = {}
    for cell, indices in score.by_game(groups).items():
        laws = registered.fit([group for group in training if group.cell != cell])
        omitted = [groups[int(i)] for i in indices]
        scores = {arm: float(score.coded(law, omitted).logs().mean()) for arm, law in laws.items()}
        results[cell] = {
            **scores,
            "difference": scores["zoon"] - scores["alone"],
            "committed_difference": float(
                primary_difference[np.isin(coded["zoon"].group, indices)].mean()
            ),
        }
    return results


def against_chance(groups: Sequence[data.Group]) -> dict[str, list[Any]]:
    real, chance = measure.against_chance(sorted(groups, key=lambda g: (g.cell, g.index)))
    score.finite(real)
    score.finite(chance)
    return {"real": real.tolist(), "chance": chance.tolist()}
