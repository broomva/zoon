"""The guarded report consumes saved state without calling either service."""

from pathlib import Path
from typing import Any
from unittest.mock import Mock

import pytest

from tests.interaction_run_support import repository
from zoon.interaction import budget, chat, data, decisions, guard, run
from zoon.pilot import clients


@pytest.fixture
def runner(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> run.Run:
    monkeypatch.setattr(budget, "chat_cap", lambda: budget.Decimal(2544))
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


def test_report_requires_finished_prerequisites(runner: run.Run) -> None:
    with pytest.raises(clients.GuardRefusal, match="report requires completed steps"):
        runner.execute("report")
    with runner.guard.lock():
        with pytest.raises(clients.GuardRefusal, match="another command holds"):
            runner.execute("report")


@pytest.mark.parametrize("step", guard.ORDER[:-1])
@pytest.mark.parametrize("outcome", list(guard.Outcome))
def test_report_carries_the_first_terminal_outcome(
    runner: run.Run, step: str, outcome: guard.Outcome
) -> None:
    save_prior(runner, terminal=step, outcome=outcome)
    state = runner.execute("report")
    assert state["payload"]["outcome"] == {
        "H2": "no verdict",
        "H3": "no verdict",
        "reason": outcome.value,
    }
    assert all(
        state["previous"][later] is None for later in guard.ORDER[guard.ORDER.index(step) + 1 : -1]
    )
