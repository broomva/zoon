"""Built-in questions with reproducible scenarios."""

from dataclasses import replace

from zoon.lab.experiments import Comparison, SweepRow, compare, sweep
from zoon.lab.scenario import Scenario

QUESTIONS = {
    "inequality": "What happens when endowments are unequal?",
    "free-rider": "What happens to the other seats when one member never contributes?",
    "blind": "What happens when no one sees anyone else's contributions?",
    "productivity": "What happens when players have different productivities?",
    "mixed": "What happens as more members ignore what others contribute?",
}


def ask(
    name: str, groups: int = Scenario.groups, seed: int = Scenario.seed
) -> Comparison | tuple[SweepRow, ...]:
    """Run a named comparison or a sweep across mixtures of the two fitted persons."""
    if name not in QUESTIONS:
        raise ValueError(f"Unknown question {name!r}. Choose from {', '.join(QUESTIONS)}.")
    if name == "mixed":
        return sweep(
            Scenario("4-FE", groups=groups, seed=seed),
            "seats",
            [("alone",) * n + ("zoon",) * (4 - n) for n in range(5)],
        )
    if name in ("inequality", "productivity"):
        base = Scenario("2-FE", groups=groups, seed=seed, name="Equal seats")
        if name == "inequality":
            alternative = replace(base, game="2-EI", name="Unequal endowments")
        else:
            alternative = replace(base, game="2-PI", name="Unequal productivity")
        return compare(base, alternative, seed=seed)
    base = Scenario("4-FE", groups=groups, seed=seed, name="All seats observing")
    if name == "blind":
        return compare(base, replace(base, observe=False, name="No seats observing"), seed=seed)
    base = replace(base, name="All four fitted persons")
    rider = replace(base, name="One free rider", seats=("free-rider", "zoon", "zoon", "zoon"))
    return compare(base, rider, seats=(2, 3, 4), seed=seed)
