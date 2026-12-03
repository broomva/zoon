"""Run the coded persons and summarize contributions and payoffs by group."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import numpy as np

from zoon.interaction import data, kernel, person, registered
from zoon.interaction.compare import SUMMARIES, summaries
from zoon.interaction.data import Rounds
from zoon.interaction.games import GAMES, Game
from zoon.interaction.measure import Floats
from zoon.lab.scenario import Scenario, fixed_band

SCOPE = (
    "Simulation from persons fitted on public goods games with two and four players "
    "over 20 rounds. Not checked against held-out groups."
)
MEASURES = (*SUMMARIES, "payoff", "efficiency")
MATERIALS = Path(__file__).parent / "materials"


@cache
def _materials() -> tuple[dict[str, person.Person], kernel.Amounts]:
    if MATERIALS.is_dir():
        manifest = MATERIALS / "data-manifest.json"
        return (
            registered.read_fitted(MATERIALS / "fitted.json", manifest),
            registered.read_amounts(MATERIALS / "amounts.json", manifest),
        )
    return registered.read_fitted(), registered.read_amounts()


def _fixed(band: int) -> kernel.Agent:
    probabilities: Floats = np.eye(5)[band]

    def agent(view: kernel.View) -> Floats:
        return probabilities

    return agent


def _agent(kind: str, laws: dict[str, person.Person]) -> kernel.Agent:
    if kind in laws:
        return kernel.Coded(laws[kind])
    bands = {"free-rider": 0, "cooperator": 4}
    return _fixed(bands[kind] if kind in bands else fixed_band(kind))


@dataclass(frozen=True)
class Summary:
    mean: float
    p10: float
    p50: float
    p90: float


@dataclass(frozen=True)
class Result:
    scenario: Scenario
    group_count: int
    share_by_round: tuple[float, ...]
    share_by_seat_round: tuple[tuple[float, ...], ...]
    group_levels: tuple[float, ...]
    summaries: dict[str, Summary | None]
    payoff_by_seat_round: tuple[tuple[float, ...], ...]
    efficiency: float
    scope: str = SCOPE


def _vectors(matrix: Floats) -> tuple[tuple[float, ...], ...]:
    return tuple(tuple(row.tolist()) for row in matrix)


def _summary(values: Floats) -> Summary | None:
    if not np.isfinite(values).all():
        return None
    return Summary(float(values.mean()), *np.percentile(values, [10, 50, 90]).tolist())


def _stats(
    rounds: Sequence[Rounds], scenario: Scenario, game: Game, seats: tuple[int, ...]
) -> tuple[Result, Floats]:
    endowments = np.array(game.endowments)[list(seats)]
    shares = np.array(rounds)[:, :, list(seats)] / endowments
    payoffs = np.array(
        [[tuple(map(float, game.payoffs(row))) for row in group] for group in rounds]
    )[:, :, list(seats)]
    maximum = sum(float(game.payoffs(game.endowments)[s]) for s in seats)
    efficiencies = payoffs.sum(axis=2).mean(axis=1) / maximum
    projected = Game(
        game.cell,
        game.treatment,
        tuple(game.endowments[s] for s in seats),
        tuple(game.productivities[s] for s in seats),
    )
    if len(seats) == 1:
        path = shares[:, :, 0]
        scores = np.column_stack(
            (
                path.mean(axis=1),
                np.full(len(rounds), np.nan),
                path[:, -5:].mean(axis=1) - path[:, :5].mean(axis=1),
                np.abs(np.diff(path, axis=1)).mean(axis=1),
                np.full(len(rounds), np.nan),
            )
        )
    else:
        scores = np.array(
            [
                summaries([tuple(row[s] for s in seats) for row in group], projected)
                for group in rounds
            ]
        )
    metrics = np.column_stack((scores, payoffs.mean(axis=(1, 2)), efficiencies))
    return Result(
        scenario,
        len(rounds),
        tuple(shares.mean(axis=(0, 2)).tolist()),
        _vectors(shares.mean(axis=0).T),
        tuple(scores[:, 0].tolist()),
        {name: _summary(metrics[:, i]) for i, name in enumerate(MEASURES)},
        _vectors(payoffs.mean(axis=0).T),
        float(efficiencies.mean()),
    ), metrics


def run_samples(scenario: Scenario, seats: tuple[int, ...]) -> tuple[Result, Floats]:
    game = scenario.rules()
    laws, amounts = _materials()
    kinds = scenario.seats or ("zoon",) * game.size
    rounds = [
        kernel.play(
            game,
            [_agent(kind, laws) for kind in kinds],
            amounts,
            scenario.seed,
            f"lab|{scenario.groups}|{n}",
            open_channel=scenario.observe,
            floor_probabilities=all(kind in laws for kind in kinds),
        ).rounds
        for n in range(scenario.groups)
    ]
    return _stats(rounds, scenario, game, seats)


def simulate(scenario: Scenario) -> Result:
    """Return the observed simulation summaries and 20-round paths."""
    return run_samples(scenario, tuple(range(scenario.rules().size)))[0]


def check(game: str, groups: int = 500, seed: int = Scenario.seed) -> tuple[Result, Result]:
    """Describe the local training groups alongside a simulation of the same preset."""
    if game not in GAMES:
        raise ValueError(f"Unknown game {game!r}. Check needs a preset.")
    source = Path("data/groups/training.json")
    if not source.is_file():
        source = data.TRAINING
    if not source.is_file():
        raise ValueError("No local data/groups/training.json. Check needs the training groups.")
    rules = GAMES[game]
    manifest = MATERIALS / "data-manifest.json" if MATERIALS.is_dir() else data.MANIFEST
    observed = [
        group.rounds for group in data.load(source, manifest=manifest) if group.cell == game
    ]
    if not observed:
        raise ValueError(f"No training groups for {game}.")
    training = Scenario(game, groups=len(observed), seed=seed, name="Training groups")
    modeled = Scenario(game, groups=groups, seed=seed, name="Simulation")
    return _stats(observed, training, rules, tuple(range(rules.size)))[0], simulate(modeled)
