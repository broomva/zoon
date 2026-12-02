"""The guarded report consumes saved state without calling either service."""

from pathlib import Path
from typing import Any
from unittest.mock import Mock

import pytest

from tests.interaction_run_support import commit, git, repository
from zoon.interaction import budget, chat, data, decisions, guard, report, run
from zoon.pilot import clients


@pytest.fixture
def runner(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> run.Run:
    monkeypatch.setattr(budget, "chat_cap", lambda: budget.Decimal(2544))
    root = repository(tmp_path / "repo", tag=False)
    (root / ".gitignore").write_bytes((data.REPO / ".gitignore").read_bytes())
    commit(root, "Ignore generated result")
    git(root, "tag", guard.TAG)
    return run.Run(root, client=clients.StubClient("decision"))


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


def test_report_repeats_with_untracked_and_committed_output(runner: run.Run) -> None:
    root = runner.guard.root
    path = root / report.RESULT_PATH
    save_prior(runner, terminal="calibrate", outcome=guard.Outcome.FIT)
    original = runner.execute("report")
    raw = path.read_bytes()
    assert b"- H2: no verdict\n- H3: no verdict\n" in raw
    assert b"- Run ended: prompted.fit raised on the recorded recalibration answers\n" in raw
    assert original["payload"]["digest"] == guard.digest(raw)
    assert git(root, "status", "--porcelain", "--untracked-files=all") == ""
    assert runner.execute("report") == original
    assert path.read_bytes() == raw

    git(root, "add", "-f", report.RESULT_PATH)
    git(root, "commit", "-m", "Publish result")
    assert runner.execute("report") == original
    assert path.read_bytes() == raw

    path.write_bytes(raw + b"dirty")
    with pytest.raises(clients.GuardRefusal, match="requires a clean work tree"):
        runner.execute("report")


def test_report_refuses_a_different_untracked_file(runner: run.Run) -> None:
    save_prior(runner, terminal="calibrate")
    (runner.guard.root / "unexpected.md").write_text("untracked")
    with pytest.raises(clients.GuardRefusal, match="requires a clean work tree"):
        runner.execute("report")


def test_report_retries_after_failed_atomic_replace(
    runner: run.Run, monkeypatch: pytest.MonkeyPatch
) -> None:
    save_prior(runner, terminal="calibrate")
    with monkeypatch.context() as patch:
        original = Path.replace

        def replace(source: Path, target: Path) -> Path:
            if target.name == "result.md":
                raise OSError("simulated replace failure")
            return original(source, target)

        patch.setattr(Path, "replace", replace)
        with pytest.raises(OSError, match="simulated replace failure"):
            runner.execute("report")
    path = runner.guard.root / report.RESULT_PATH
    assert not path.exists()
    assert not list(path.parent.iterdir())
    assert runner.execute("report")["payload"]["digest"] == guard.digest(path.read_bytes())
