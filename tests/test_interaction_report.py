"""The guarded report consumes saved state without calling either service."""

from pathlib import Path
from typing import Any
from unittest.mock import Mock

import pytest

from tests.interaction_run_support import repository
from zoon.interaction import chat, data, decisions, guard, run
from zoon.pilot import clients


@pytest.fixture
def runner(tmp_path: Path) -> run.Run:
    return run.Run(repository(tmp_path / "repo"), client=clients.StubClient("decision"))


def save_prior(
    runner: run.Run, *, terminal: str | None = None, outcome: guard.Outcome = guard.Outcome.CAP
) -> None:
    gate = runner.guard
    with gate.lock():
        for step in guard.ORDER[:-1]:
            gate.before(step)
            payload: dict[str, Any] = {}
            if step == terminal:
                payload["outcome"] = {
                    "H2": "no verdict",
                    "H3": "no verdict",
                    "reason": outcome.name,
                }
            gate.save(
                step,
                payload,
                families=("decision", "chat"),
                status="terminal" if step == terminal else "completed",
                reason=outcome.value if step == terminal else "",
            )
            if step == terminal:
                break


def test_report_dispatch_never_opens_calling_sessions_or_the_second_seal(
    runner: run.Run, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    save_prior(runner)
    forbidden = Mock(side_effect=AssertionError("report opened a calling or scoring session"))
    monkeypatch.setattr(decisions, "Session", forbidden)
    monkeypatch.setattr(chat, "Session", forbidden)
    monkeypatch.setattr(data, "open_held_out", forbidden)
    monkeypatch.setattr(run, "Run", lambda **_: runner)
    assert run.main(["report"]) == 0
    assert capsys.readouterr().out == "[interaction live] report = completed\n"
    forbidden.assert_not_called()
