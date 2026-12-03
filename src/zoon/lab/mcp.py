"""Expose the simulation lab as local MCP tools over stdio."""

import json
from importlib import import_module
from typing import Any

from zoon import lab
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


def main() -> None:
    try:
        server_type = import_module("mcp.server").MCPServer
    except ModuleNotFoundError as error:
        if error.name != "mcp":
            raise
        raise SystemExit(f"Install zoon[mcp] to run the MCP server.\n{SCOPE}") from error
    server = server_type("zoon-lab")
    for tool in (list_games, simulate, compare, sweep, ask):
        server.add_tool(tool)
    server.run("stdio")


if __name__ == "__main__":
    main()
