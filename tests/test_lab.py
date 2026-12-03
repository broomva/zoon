"""The simulation lab, its entry points and its offline outputs."""

import asyncio
import json
import sys
from dataclasses import replace
from pathlib import Path

import pytest

from zoon.interaction import data
from zoon.interaction.games import GAMES, ROUNDS
from zoon.lab import Scenario, compare, simulate, sweep
from zoon.lab import mcp as tools
from zoon.lab.__main__ import main
from zoon.lab.questions import QUESTIONS
from zoon.lab.simulation import SCOPE


def test_simulation_is_reproducible_and_fixed_seats_are_exact() -> None:
    scenario = Scenario("4-AI", seats=("free-rider", "cooperator", "fixed:1/3", "alone"), groups=4)
    result = simulate(scenario)
    assert result == simulate(scenario)
    assert len(result.group_levels) == 4
    assert len(result.share_by_round) == ROUNDS
    assert len(result.share_by_seat_round) == len(result.payoff_by_seat_round) == 4
    assert all(len(row) == ROUNDS for row in result.payoff_by_seat_round)
    assert all(0 <= value <= 1 for value in (*result.group_levels, *result.share_by_round))
    zero, full, fixed, _ = result.share_by_seat_round
    assert zero == (0,) * ROUNDS
    assert full == (1,) * ROUNDS
    assert all(0 < value <= 1 / 3 for value in fixed)
    assert 0 <= result.efficiency <= 1
    for summary in result.summaries.values():
        assert summary is not None and summary.p10 <= summary.p50 <= summary.p90


def test_payoffs_use_the_full_game() -> None:
    scenario = Scenario("2-FE", seats=("free-rider", "cooperator"), groups=2)
    result = simulate(scenario)
    game = GAMES["2-FE"]
    assert result.payoff_by_seat_round == tuple(
        (float(payoff),) * ROUNDS for payoff in game.payoffs((0, 24))
    )
    assert simulate(replace(scenario, seats=("cooperator",) * 2)).efficiency == pytest.approx(1)


def test_same_scenario_bootstraps_to_zero() -> None:
    scenario = Scenario("4-AI", groups=5)
    result = compare(scenario, scenario, seats=[2, 3], resamples=50)
    assert result.paired and result.seats == (2, 3)
    for diff in result.differences.values():
        assert diff and diff.change == 0 and diff.low <= 0 <= diff.high
    one_seat = compare(scenario, scenario, seats=[1], resamples=2)
    assert one_seat.differences["members apart"] is None
    assert one_seat.differences["type gap"] is None


def test_custom_scenario_round_trip_and_fit_limits() -> None:
    scenario = Scenario(endowments=(36, 12), productivities=(1.3, 1.9), groups=2)
    assert Scenario.from_json(scenario.to_json()) == scenario
    assert len(simulate(scenario).share_by_seat_round) == 2
    with pytest.raises(ValueError, match="two or four"):
        Scenario(endowments=(24,) * 3, productivities=(1.6,) * 3)
    with pytest.raises(ValueError, match="12, 24 and 36"):
        replace(scenario, endowments=(20, 24))
    assert [row.result.scenario.observe for row in sweep(scenario, "observe", [True, False])] == [
        True,
        False,
    ]


def test_cli_commands(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    scenario = tmp_path / "scenario.json"
    scenario.write_text(Scenario("2-FE", groups=2, name="<scenario>").to_json(), encoding="utf-8")
    report = tmp_path / "report.html"
    commands = [
        ["games"],
        ["run", "--game", "2-FE", "--seat", "1=cooperator", "--no-observe", "--groups", "2"],
        ["run", str(scenario), "--json", "--html", str(report)],
        ["compare", str(scenario), str(scenario), "--seats", "1"],
        ["sweep", str(scenario), "observe", "true", "false"],
        *[["ask", name, "--groups", "2", "--seed", "7"] for name in QUESTIONS],
    ]
    for command in commands:
        assert main(command) == 0
        output = capsys.readouterr().out
        if "--json" in command:
            payload = json.loads(output)
            assert payload["scope"] == SCOPE
            assert payload["result"]["scenario"]["name"] == "<scenario>"
        else:
            assert output.strip().endswith(SCOPE)
    document = report.read_text(encoding="utf-8")
    assert "<svg" in document and "Scenario JSON" in document and SCOPE in document
    assert "http" not in document and "&lt;scenario&gt;" in document


def test_training_check(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    source = tmp_path / "training.json"
    monkeypatch.setattr(data, "TRAINING", source)
    with pytest.raises(SystemExit, match="2"):
        main(["check", "2-FE", "--groups", "2"])
    assert "No local data/groups/training.json" in capsys.readouterr().err
    source.touch()

    def load(training: Path, *, manifest: Path) -> list[data.Group]:
        assert training == source and manifest.name == "data-manifest.json"
        return [data.Group("2-FE", "0", ((0, 24),) * ROUNDS)]

    monkeypatch.setattr(data, "load", load)
    assert main(["check", "2-FE", "--groups", "2"]) == 0
    output = capsys.readouterr().out
    assert "Training groups" in output and "Round" in output and "0.500" in output


def test_mcp_functions_are_callable_without_the_server() -> None:
    scenario = {"game": "2-FE", "groups": 2}
    outputs = (
        tools.list_games(),
        tools.simulate(scenario),
        tools.compare(scenario, scenario, resamples=10),
        tools.sweep(scenario, "observe", [True, False]),
        tools.ask("free-rider", groups=2),
    )
    for output in outputs:
        assert output["result"]["scope"] == SCOPE
        assert output["text"].endswith(SCOPE)
        json.dumps(output, allow_nan=False)


def test_mcp_stdio_when_extra_is_installed() -> None:
    mcp = pytest.importorskip("mcp")

    async def use_server() -> None:
        params = mcp.StdioServerParameters(command=sys.executable, args=["-m", "zoon.lab.mcp"])
        async with (
            mcp.stdio_client(params) as (read, write),
            mcp.ClientSession(read, write) as client,
        ):
            await client.initialize()
            assert {tool.name for tool in (await client.list_tools()).tools} == {
                "list_games",
                "simulate",
                "compare",
                "sweep",
                "ask",
                "react_example",
                "react",
            }
            response = await client.call_tool("simulate", {"scenario": {"groups": 2}})
            assert not response.is_error
            assert response.structured_content["result"]["scope"] == SCOPE

    asyncio.run(asyncio.wait_for(use_server(), timeout=20))
