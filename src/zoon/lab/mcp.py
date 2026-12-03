"""Expose the simulation lab as local MCP tools over stdio."""

import json
from importlib import import_module
from typing import Any

from zoon import audience, lab
from zoon.lab.questions import QUESTIONS
from zoon.lab.report import Report, experiment_report
from zoon.lab.simulation import SCOPE


def _answer(report: Report) -> dict[str, Any]:
    return {"result": report.payload(), "text": report.text()}


def list_games() -> dict[str, Any]:
    """List the eight preset games and their endowments and productivities."""
    return _answer(Report("Preset games", games=True))


def simulate(scenario: dict[str, Any]) -> dict[str, Any]:
    """Simulate a scenario object and return round paths, group summaries and payoffs."""
    config = lab.Scenario.from_json(json.dumps(scenario))
    return _answer(Report(config.label, (lab.simulate(config),)))


def compare(
    a: dict[str, Any],
    b: dict[str, Any],
    seats: list[int] | None = None,
    resamples: int = 2000,
    seed: int = lab.Scenario.seed,
) -> dict[str, Any]:
    """Compare scenario objects B minus A, optionally for selected one-based seats."""
    left = lab.Scenario.from_json(json.dumps(a))
    right = lab.Scenario.from_json(json.dumps(b))
    result = lab.compare(left, right, seats=seats, resamples=resamples, seed=seed)
    return _answer(experiment_report("Scenario comparison", result))


def sweep(base: dict[str, Any], field: str, values: list[Any]) -> dict[str, Any]:
    """Repeat a scenario with one field set to each of the supplied values."""
    config = lab.Scenario.from_json(json.dumps(base))
    return _answer(experiment_report(f"Varying {field}", lab.sweep(config, field, values), field))


def ask(
    name: str, groups: int = lab.Scenario.groups, seed: int = lab.Scenario.seed
) -> dict[str, Any]:
    """Run inequality, free-rider, blind, productivity or mixed."""
    result = lab.ask(name, groups, seed)
    return _answer(experiment_report(QUESTIONS[name], result))


def react_example() -> dict[str, Any]:
    """Return an example scenario object for react, to edit."""
    return {"scenario": audience.EXAMPLE.to_dict(), "scales": sorted(audience.SCALES)}


def react(scenario: dict[str, Any], model: str = "haiku", rater: str = "") -> dict[str, Any]:
    """Show variants of an announcement or product to simulated people and compare reactions.

    The scenario object holds: name; variants (label to text, one to six); audience (a list
    of name, who, share and ages); scale (purchase, try, support or share, or five labels
    with a question); and optionally question, setting, people, seed and traits. This asks
    a language model through the local claude command and takes about a minute. The reply
    is a model's guess at reactions, not a measurement of real people. Set rater to
    gemini-decision-1 to have that model rate the answers instead of the one that wrote
    them; the server then needs GEMINI_API_KEY in its environment.
    """
    scorer = audience.GeminiDecisions(rater) if rater else None
    if scorer:
        scorer.key()
    study = audience.run(
        audience.Scenario.from_dict(scenario), audience.ClaudeCLI(model), rater=scorer
    )
    summary = study.summary()
    return {"result": summary, "text": audience.text(summary)}


def main() -> None:
    try:
        server_type = import_module("mcp.server").MCPServer
    except ModuleNotFoundError as error:
        if error.name != "mcp":
            raise
        raise SystemExit(f"Install zoon[mcp] to run the MCP server.\n{SCOPE}") from error
    server = server_type("zoon-lab")
    for tool in (list_games, simulate, compare, sweep, ask, react_example, react):
        server.add_tool(tool)
    server.run("stdio")


if __name__ == "__main__":
    main()
