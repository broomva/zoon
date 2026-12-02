"""Guarded scoring with synthetic sources and injected decision replies."""

import json
from pathlib import Path

import pytest

from tests.test_interaction_seal import ready, sealed_repository
from zoon.interaction import data, guard, run, steps
from zoon.pilot import clients


def prepared(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> run.Run:
    root, _ = sealed_repository(tmp_path, monkeypatch)
    runner = run.Run(root, client=clients.StubClient("decision"))
    with runner.guard.lock():
        ready(runner.guard)
    return runner


def test_dispatch_uses_the_guard_and_failure_handler(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    runner = prepared(tmp_path, monkeypatch)

    def fail(driver: steps.Steps) -> dict[str, int]:
        assert driver.guard.checked_step == "held-out"
        running = driver.guard.state("held-out")
        assert running is not None and running["status"] == "running"
        driver.payload["diagnostic"] = 7
        raise ValueError("synthetic failure")

    monkeypatch.setattr(steps.Steps, "held_out", fail)
    monkeypatch.setattr(run, "Run", lambda **kwargs: runner)
    assert run.main(["held-out"]) == 1
    assert capsys.readouterr().err == "ValueError: synthetic failure\n"
    path = runner.guard.directory / "held-out.json"
    state = json.loads(path.read_bytes())
    assert state["status"] == "interrupted"
    assert state["payload"]["diagnostic"] == 7

    monkeypatch.setattr(steps.Steps, "held_out", lambda self: {"diagnostic": 8})
    assert run.main(["held-out"]) == 0
    assert "held-out = completed" in capsys.readouterr().out
    assert json.loads(path.read_bytes())["payload"]["diagnostic"] == 8
    assert run.main(["held-out"]) == 1
    assert "completed calling step cannot be repeated" in capsys.readouterr().err


@pytest.mark.parametrize("fault", ["record", "reader"])
def test_seal_runs_under_the_lock_once_and_distinguishes_reader_faults(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fault: str
) -> None:
    runner = prepared(tmp_path, monkeypatch)
    opened = 0

    def fail(permit: object) -> list[data.Group]:
        nonlocal opened
        assert guard.require_permit(permit) is runner.guard
        opened += 1
        if fault == "record":
            raise data.RecordFault("bad contribution")
        raise ValueError("reader failed")

    monkeypatch.setattr(data, "open_held_out", fail)
    if fault == "record":
        state = runner.execute("held-out")
        assert state["status"] == "terminal"
        assert state["payload"]["outcome"] == {
            "H2": "no verdict",
            "H3": "no verdict",
            "reason": "RECORDS",
        }
    else:
        with pytest.raises(ValueError, match="reader failed"):
            runner.execute("held-out")
        state = json.loads((runner.guard.directory / "held-out.json").read_bytes())
        assert state["status"] == "interrupted"
    assert opened == 1
