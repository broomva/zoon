"""The command entry point runs the experiment with chat omitted."""

import json
import os
import shutil
from collections.abc import Callable, Mapping, Sequence
from functools import cache
from pathlib import Path
from typing import Any, Never

import numpy as np
import pytest

from tests.test_interaction_held_out import reduced_intervals as reduced_intervals
from tests.test_interaction_seal import sealed_repository
from zoon.interaction import (
    chat,
    data,
    held_out,
    kernel,
    person,
    registered,
    report,
    run,
    score,
    simulation,
)
from zoon.interaction.games import GAMES, Game
from zoon.interaction.guard import digest
from zoon.interaction.measure import Floats
from zoon.pilot import clients


@pytest.fixture
def synthetic_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, reduced_intervals: None
) -> Callable[[str, chat.Client | None], tuple[dict[str, Any], str]]:
    sealed, _ = sealed_repository(tmp_path / "sealed", monkeypatch)
    monkeypatch.delenv("ZOON_INTERACTION_DATA", raising=False)
    runner = run.Run
    laws = registered.read_fitted()

    def fit(_training: Sequence[data.Group]) -> dict[str, person.Person]:
        return laws

    monkeypatch.setattr(registered, "fit", fit)
    # Supply reproducible game logs at the simulation boundary. Each arm has a
    # different law with a complete ensemble in every game.
    table = registered.read_amounts()
    amounts = kernel.Amounts({key: values[:1] for key, values in table.rows.items()})

    @cache
    def games(arm: str, groups: int) -> score.Simulation:
        offset = (*simulation.BAND_ARMS, "chat").index(arm)

        def probabilities(view: kernel.View) -> Floats:
            weights = np.arange(1, 6, dtype=float)
            return np.roll(weights, offset + view.seat + len(view.history) // 5) / weights.sum()

        return score.simulate(probabilities, amounts, open_channel=arm != "alone", groups=groups)

    def bands(store: simulation.Store, _session: Any, groups: int) -> None:
        if not store.guard.run_chat:
            started = store.guard.state("closed-loop")
            assert started is not None and started["status"] == "running"
            assert started["payload"]["chat"]["endings"] == [
                {"cause": "NOT_RUN", "step": "closed-loop"}
            ]
        assert groups == score.SIMULATED_GROUPS
        for arm in simulation.BAND_ARMS:
            paths: dict[str, str] = {}
            for cell, logs in games(arm, groups).logs.items():
                paths.update(store.record(arm, cell, logs))
            store.payload["digests"].update(paths)
            store.payload["simulations"][arm] = sorted(paths)
        store.save()

    def chat_games(store: simulation.Store, session: chat.Session, groups: int) -> None:
        assert groups == score.SIMULATED_GROUPS
        paths: dict[str, str] = {}
        for cell, logs in games("chat", groups).logs.items():
            game = GAMES[cell]
            group = f"{score.SIMULATION_PREFIX}|{cell}|0"
            view = kernel.View(game, 0, ())
            session.ask(chat.Identity(cell, group, 0, 0, 1), chat.request(view))
            paths.update(store.record("chat", cell, logs))
        store.payload["chat_logs"] = paths

    def rebuild_chat(
        transcript: chat.Transcript, expected_digest: str, lines: int
    ) -> Callable[[Game, str, str], kernel.Run]:
        raw = transcript.read_bytes()
        assert digest(raw) == expected_digest and raw.count(b"\n") == lines

        def rebuild(game: Game, group: str, expected: str) -> kernel.Run:
            log = games("chat", score.SIMULATED_GROUPS).logs[game.cell][
                int(group.rsplit("|", 1)[1])
            ]
            assert digest(log.bytes) == expected
            return log

        return rebuild

    def prompted_replayed(
        game: kernel.Run, _calibration: Any, _entries: Mapping[str, clients.Entry]
    ) -> bool:
        header = json.loads(game.log[0])
        slot = int(header["group"].rsplit("|", 1)[1])
        return game == games("prompted", score.SIMULATED_GROUPS).logs[header["cell"]][slot]

    monkeypatch.setattr(simulation.Store, "bands", bands)
    monkeypatch.setattr(simulation.Store, "chat", chat_games)
    monkeypatch.setattr(chat, "recorded_game_rebuilder", rebuild_chat)
    monkeypatch.setattr(report, "prompted_matches", prompted_replayed)

    read_groups = held_out.read_groups

    def check_groups(gate: Any) -> list[data.Group]:
        groups = read_groups(gate)
        assert len(groups) == 143
        assert {group.cell for group in groups} == set(GAMES)
        assert len({group.rounds for group in groups}) == len(groups)
        return groups

    monkeypatch.setattr(held_out, "read_groups", check_groups)

    def execute(label: str, chat_client: chat.Client | None) -> tuple[dict[str, Any], str]:
        root = shutil.copytree(sealed, tmp_path / label)
        monkeypatch.setattr(data, "MANIFEST", root / "interaction" / "data-manifest.json")

        def local(**kwargs: Any) -> run.Run:
            return runner(
                root, client=clients.StubClient("decision"), chat_client=chat_client, **kwargs
            )

        monkeypatch.setattr(run, "Run", local)
        states: dict[str, Any] = {}
        for step in run.ORDER:
            command = [step]
            if step == "report":
                # A repair reason passes the same validation in every step.
                command += ["--repair", "Use the recorded inputs"]
            assert run.main(command) == 0, step
            path = root / "data" / "interaction" / "run" / "live" / f"{step}.json"
            states[step] = json.loads(path.read_bytes())
            assert states[step]["status"] == "completed"
        result = root / report.RESULT_PATH
        return states, result.read_text()

    return execute


def test_registered_commands_omit_chat(
    synthetic_run: Callable[[str, chat.Client | None], tuple[dict[str, Any], str]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def unexpected(*_args: object, **_kwargs: object) -> Never:
        pytest.fail("registered commands touched a chat client, transcript or credential")

    monkeypatch.delenv("ZOON_VERTEX_PROJECT", raising=False)
    monkeypatch.delenv("GOOGLE_APPLICATION_CREDENTIALS", raising=False)
    getenv = type(os.environ).__getitem__

    def environment_value(environ: Any, key: str) -> str:
        if key == "ZOON_VERTEX_PROJECT":
            unexpected()
        return getenv(environ, key)

    with monkeypatch.context() as absent:
        absent.setattr(type(os.environ), "__getitem__", environment_value)
        absent.setattr(chat, "VertexClient", unexpected)
        absent.setattr(chat, "StubClient", unexpected)
        absent.setattr(chat, "access_token", unexpected)
        absent.setattr(chat, "Transcript", unexpected)
        absent.setattr(chat, "post", unexpected)
        absent.setattr(chat, "get", unexpected)
        states, result = synthetic_run("omitted", None)

    for step in run.ORDER[1:]:
        state = states[step]
        record = state["payload"]["chat"]
        assert record["status"] == "unusable"
        assert record["cause"] == "NOT_RUN"
        assert set(state["transcripts"]) == {"decision"}
        if step != "report":
            assert record["calls"] == 0 and record["spending"] == "0"
            assert record["endings"] == [{"cause": "NOT_RUN", "step": "closed-loop"}]
    closed = states["closed-loop"]["payload"]
    assert "chat_logs" not in closed
    assert {arm: len(paths) for arm, paths in closed["simulations"].items()} == dict.fromkeys(
        simulation.BAND_ARMS, len(GAMES) * score.SIMULATED_GROUPS
    )
    recall = states["recall"]["payload"]
    assert recall["stopped_by"] == "NOT_RUN"
    assert recall["recall"] == [
        {
            "game": cell,
            "response": None,
            "flagged": False,
            "line": None,
            "status": "not asked",
            "entry_digest": None,
        }
        for cell in sorted(GAMES)
    ]
    held = states["held-out"]["payload"]
    assert held["chat_comparison"] is None
    assert set(held["coverage"]) == set(simulation.BAND_ARMS)
    assert "## Chat arm\n\n- Status: unusable\n- Cause: NOT_RUN\n" in result
    assert result.count("- Status: not asked\n") == len(GAMES)
    assert "Chat comparison" not in result

    monkeypatch.setattr(chat, "RUN", True)
    enabled, enabled_result = synthetic_run("included", chat.StubClient())
    comparison = enabled["held-out"]["payload"]
    assert enabled["report"]["payload"]["chat"] == {"status": "usable", "cause": None}
    assert comparison["chat_comparison"] is not None
    assert set(comparison["coverage"]) == {*simulation.BAND_ARMS, "chat"}
    assert "Chat comparison" in enabled_result
    estimates: set[float] = set()
    for hypothesis in ("h2", "h3"):
        assert set(held[hypothesis]) == {"alone", "prompted"}
        assert held[hypothesis] == comparison[hypothesis]
        estimates.update(row["estimate"] for row in held[hypothesis].values())
    assert len(estimates) == 4
    assert states["report"]["payload"]["outcome"] == enabled["report"]["payload"]["outcome"]
    assert states["report"]["payload"]["outcome"] == held["outcome"]
    assert set(held["outcome"]) == {"H2", "H3"}
    assert "no verdict" not in held["outcome"].values()


@pytest.mark.parametrize("step", run.ORDER)
def test_registered_commands_refuse_end_chat(
    step: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def construct(**_kwargs: Any) -> Never:
        pytest.fail("the flag must be refused before constructing the run")

    monkeypatch.setattr(run, "Run", construct)
    assert run.main([step, "--end-chat", "Unavailable"]) == 1
    assert capsys.readouterr().err == (
        "GuardRefusal: --end-chat is unavailable because the chat arm is not run\n"
    )
