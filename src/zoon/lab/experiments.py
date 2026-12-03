"""Compare group means and vary one scenario field at a time."""

from collections.abc import Sequence
from dataclasses import dataclass, fields, replace

import numpy as np

from zoon.interaction.measure import Floats
from zoon.lab.scenario import Scenario
from zoon.lab.simulation import MEASURES, SCOPE, Result, run_samples, simulate


@dataclass(frozen=True)
class Difference:
    change: float
    low: float
    high: float
    sentence: str


@dataclass(frozen=True)
class Comparison:
    a: Result
    b: Result
    seats: tuple[int, ...] | None
    paired: bool
    resamples: int
    seed: int
    differences: dict[str, Difference | None]
    scope: str = SCOPE


@dataclass(frozen=True)
class SweepRow:
    value: object
    result: Result


def _sentence(measure: str, a: str, b: str, change: float, low: float, high: float) -> str:
    if a == b:
        a, b = "scenario A", "scenario B"
    if measure == "level" and (high < 0 or low > 0):
        direction = "less" if change < 0 else "more"
        near, far = sorted((abs(low), abs(high)))
        return (
            f"With {b}, the measured seats contribute {abs(change):.3f} {direction} of "
            f"their endowment on average than with {a} "
            f"(95% interval {near:.3f} to {far:.3f} {direction})."
        )
    label = "mean contribution share" if measure == "level" else measure
    return (
        f"From {a} to {b}, {label} changes by {change:+.3f} "
        f"(95% interval {low:+.3f} to {high:+.3f})."
    )


def _selection(scenario: Scenario, seats: tuple[int, ...] | None) -> tuple[int, ...]:
    size = scenario.rules().size
    if seats is None:
        return tuple(range(size))
    if (
        not seats
        or len(set(seats)) != len(seats)
        or any(type(s) is not int or not 1 <= s <= size for s in seats)
    ):
        raise ValueError(f"Provide distinct seat numbers between 1 and {size}.")
    return tuple(s - 1 for s in seats)


def compare(
    a: Scenario,
    b: Scenario,
    *,
    seats: Sequence[int] | None = None,
    resamples: int = 2000,
    seed: int = Scenario.seed,
) -> Comparison:
    """Estimate B minus A by group bootstrap, using one-based seat numbers."""
    if type(resamples) is not int or resamples < 1:
        raise ValueError("Resamples must be a positive integer.")
    if type(seed) is not int or seed < 0:
        raise ValueError("Bootstrap seed must be a non-negative integer.")
    selected = tuple(sorted(seats)) if seats is not None else None
    a_seats = _selection(a, selected)
    b_seats = _selection(b, selected)
    left, x = run_samples(a, a_seats)
    right, y = run_samples(b, b_seats)
    paired = (a.rules().cell, a.seed, a.groups) == (b.rules().cell, b.seed, b.groups)
    rng = np.random.default_rng(seed)
    draws: Floats = np.empty((resamples, len(MEASURES)))
    for start in range(0, resamples, 128):
        stop = min(resamples, start + 128)
        a_draw = rng.integers(len(x), size=(stop - start, len(x)))
        b_draw = a_draw if paired else rng.integers(len(y), size=(stop - start, len(y)))
        draws[start:stop] = y[b_draw].mean(axis=1) - x[a_draw].mean(axis=1)

    differences: dict[str, Difference | None] = {}
    for i, measure in enumerate(MEASURES):
        if not np.isfinite(draws[:, i]).all():
            differences[measure] = None
            continue
        change = float(y[:, i].mean() - x[:, i].mean())
        low, high = map(float, np.percentile(draws[:, i], [2.5, 97.5]))
        sentence = _sentence(measure, left.scenario.label, right.scenario.label, change, low, high)
        differences[measure] = Difference(change, low, high, sentence)
    return Comparison(left, right, selected, paired, resamples, seed, differences)


FIELDS = tuple(field.name for field in fields(Scenario))


def sweep(base: Scenario, field: str, values: Sequence[object]) -> tuple[SweepRow, ...]:
    """Replace one scenario field with each value and simulate in input order."""
    if field not in FIELDS:
        raise ValueError(f"Unknown scenario field {field!r}. Choose from {', '.join(FIELDS)}.")
    if not values:
        raise ValueError("Provide at least one sweep value.")
    return tuple(SweepRow(value, simulate(replace(base, **{field: value}))) for value in values)
