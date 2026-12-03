"""The guarded report consumes saved state without calling either service."""

import json
import shutil
from collections.abc import Sequence
from dataclasses import asdict, replace
from functools import partial
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import numpy as np
import pytest

from tests.interaction_run_support import commit, git, repository
from tests.test_interaction_seal import sealed_repository
from zoon.interaction import (
    budget,
    chat,
    data,
    decisions,
    guard,
    held_out,
    kernel,
    prompted,
    registered,
    report,
    run,
    score,
    simulation,
    steps,
)
from zoon.interaction.games import GAMES
from zoon.interaction.measure import Floats
from zoon.pilot import clients


@pytest.fixture
def registered_runner(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> run.Run:
    monkeypatch.setattr(budget, "chat_cap", lambda: budget.Decimal(2544))
    monkeypatch.setattr(report, "null_checks", Mock(return_value={"Synthetic null check": True}))
    root = repository(tmp_path / "repo", tag=False)
    (root / ".gitignore").write_bytes((data.REPO / ".gitignore").read_bytes())
    commit(root, "Ignore generated result")
    git(root, "tag", guard.TAG)
    return run.Run(root, client=clients.StubClient("decision"))


@pytest.fixture
def runner(registered_runner: run.Run, monkeypatch: pytest.MonkeyPatch) -> run.Run:
    monkeypatch.setattr(simulation, "GAMES", {})
    return registered_runner


def save_prior(
    runner: run.Run,
    *,
    terminal: str | None = None,
    outcome: guard.Outcome = guard.Outcome.CAP,
    payloads: dict[str, dict[str, Any]] | None = None,
) -> None:
    gate = runner.guard
    with gate.lock():
        for step in guard.ORDER[:-1]:
            gate.before(step)
            payload = dict((payloads or {}).get(step, {}))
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
    monkeypatch.setattr(run, "Run", Mock(return_value=runner))
    assert run.main(["report"]) == 0
    assert capsys.readouterr().out == "[interaction live] report = completed\n"
    forbidden.assert_not_called()


def test_report_command_announces_replacing_stale_result(
    runner: run.Run, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    save_prior(runner, terminal="calibrate")
    monkeypatch.setattr(run, "Run", Mock(return_value=runner))
    assert run.main(["report"]) == 0
    path = runner.guard.root / report.RESULT_PATH
    saved = path.read_bytes()
    assert "Rewrote" not in capsys.readouterr().out
    path.write_bytes(b"stale result")
    assert run.main(["report"]) == 0
    assert path.read_bytes() == saved
    assert "[report] Result changed. Rewrote the existing file." in capsys.readouterr().out
    assert run.main(["report"]) == 0
    assert "Rewrote" not in capsys.readouterr().out


def test_report_requires_finished_prerequisites(runner: run.Run) -> None:
    with pytest.raises(clients.GuardRefusal, match="report requires completed steps"):
        runner.execute("report")
    with runner.guard.lock(), pytest.raises(clients.GuardRefusal, match="another command holds"):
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


@pytest.mark.parametrize("step", ["calibrate", "report"])
@pytest.mark.parametrize("kind", ["directory", "symlink"])
def test_guard_refuses_a_nonregular_result_path(runner: run.Run, step: str, kind: str) -> None:
    if step == "report":
        save_prior(runner, terminal="calibrate")
    gate = runner.guard
    path = gate.root / report.RESULT_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    if kind == "directory":
        path.mkdir()
        (path / "nested.md").write_text("Hidden content")
    else:
        path.symlink_to("absent.md")
    binding = gate.binding()
    with pytest.raises(
        clients.GuardRefusal, match="report output must be a regular file or absent"
    ):
        runner.execute(step)
    assert gate.binding() == binding
    assert not (gate.directory / f"{step}.json").exists()


@pytest.mark.parametrize("repair", [None, "Restore execution"])
def test_report_retries_after_failed_atomic_replace(
    runner: run.Run, monkeypatch: pytest.MonkeyPatch, repair: str | None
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
    head = commit_repair(runner) if repair else None
    assert runner.execute("report", repair=repair)["payload"]["digest"] == guard.digest(
        path.read_bytes()
    )
    if head is not None:
        assert_report_repair(runner, head)


def test_report_lists_a_new_repair_and_updates_the_result(
    runner: run.Run, capsys: pytest.CaptureFixture[str]
) -> None:
    save_prior(runner, terminal="calibrate")
    first = runner.execute("report")
    head = commit_repair(runner)
    with pytest.raises(clients.GuardRefusal, match="changed code requires a declared repair"):
        runner.execute("report")
    second = runner.execute("report", repair="Restore execution")
    assert first["payload"]["digest"] != second["payload"]["digest"]
    assert "Result changed" in capsys.readouterr().out
    assert_report_repair(runner, head)
    assert runner.execute("report") == second


def commit_repair(runner: run.Run) -> str:
    root = runner.guard.root
    (root / "src/code.py").write_text("value = 2\n")
    return commit(root, "Restore execution")


def assert_report_repair(runner: run.Run, head: str) -> None:
    gate = runner.guard
    text = (gate.root / report.RESULT_PATH).read_text()
    binding = gate.binding()
    assert binding is not None
    (repair,) = binding["repairs"]
    assert table_rows(text, "Repairs") == [
        ["1", head, "Restore execution", "src/code.py", repair["digest"]]
    ]
    assert table_rows(text, "Files differing from registration") == [
        ["src/code.py", "100644:" + guard.digest(b"value = 2\n")]
    ]


@pytest.mark.parametrize("repair", [None, "Restore execution"])
def test_report_refuses_unrelated_changes_before_saving(
    runner: run.Run, repair: str | None
) -> None:
    save_prior(runner, terminal="calibrate")
    runner.execute("report")
    gate = runner.guard
    paths = [gate.directory / name for name in ("binding.json", "report.json")]
    paths.append(gate.root / report.RESULT_PATH)
    before = [path.read_bytes() for path in paths]
    if repair is not None:
        commit_repair(runner)
    (gate.root / "docs/extra.md").write_text("A separate change\n")
    commit(gate.root, "Update documentation")
    with pytest.raises(clients.GuardRefusal, match="report must reproduce the same output"):
        runner.execute("report", repair=repair)
    assert [path.read_bytes() for path in paths] == before


def scored_rows() -> dict[str, Any]:
    return {
        hypothesis: {
            arm: held_out.comparison(np.array([1.0, 0.5, 1.5]), 0.1)
            for arm in ("alone", "prompted")
        }
        for hypothesis in ("h2", "h3")
    }


def save_band_result(
    runner: run.Run,
    monkeypatch: pytest.MonkeyPatch,
    terminal: guard.Outcome | None = None,
    fault: str = "",
) -> str:
    gate = runner.guard
    directory = gate.root / "interaction"
    amounts = registered.read_amounts(directory / "amounts.json", directory / "data-manifest.json")
    calibration = prompted.Recalibration(1.5, (0.1, 0.2, -0.3, 0.4))
    game = GAMES["2-FE"]
    monkeypatch.setattr(score, "SIMULATED_GROUPS", 1)
    monkeypatch.setattr(simulation, "GAMES", {game.cell: game})

    def uniform(view: kernel.View) -> Floats:
        return np.full(5, 0.2)

    with gate.lock():
        gate.before("calibrate")
        gate.save(
            "calibrate",
            {"recalibration": calibration.numbers.tolist()},
            families=("decision", "chat"),
            status="completed",
        )
        gate.before("closed-loop")
        session = decisions.Session(
            gate.transcript_directory, runner.client, budget.DECISION_CAP, gate.identity
        )
        payload: dict[str, Any] = {}
        store = simulation.Store(gate, payload, lambda: None)
        for arm in simulation.BAND_ARMS:
            if fault == "missing" and arm == "prompted":
                continue
            agent = (
                simulation.Prompted(session, calibration)
                if arm == "prompted" and fault != "closed prompted"
                else uniform
            )
            opened = arm != "alone"
            if (fault, arm) in (("wrong arm", "alone"), ("closed prompted", "prompted")):
                opened = not opened
            play = kernel.play(
                game,
                [agent] * game.size,
                amounts,
                20261120,
                "registered|2-FE|0",
                open_channel=opened,
            )
            outputs = store.record(arm, game.cell, (play,))
            name = next(iter(outputs))
            if arm == "prompted":
                if fault in ("extra", "duplicate"):
                    number = "1" if fault == "extra" else "00"
                    extra = name.removesuffix("0.jsonl") + f"{number}.jsonl"
                    simulation.write(gate.storage / extra, play.bytes)
                    outputs[extra] = guard.digest(play.bytes)
                if fault == "deep nesting":
                    raw = b"[" * 20000 + b"]" * 20000 + b"\n"
                    simulation.write(gate.storage / name, raw)
                    outputs[name] = guard.digest(raw)
            payload["digests"].update(outputs)
        gate.save("closed-loop", payload, families=("decision", "chat"), status="completed")
        for step, payload in (
            ("recall", {}),
            ("held-out", {**scored_rows(), "outcome": {"H2": "passed", "H3": "passed"}}),
        ):
            gate.before(step)
            stopped = terminal if step == "held-out" else None
            if stopped is not None:
                payload["outcome"] = {
                    "H2": "no verdict",
                    "H3": "no verdict",
                    "reason": stopped.name,
                }
            gate.save(
                step,
                payload,
                families=("decision", "chat"),
                status="terminal" if stopped else "completed",
                reason=stopped.value if stopped else "",
            )
    return (
        (gate.directory / "closed-loop/prompted/2-FE/0.jsonl").relative_to(gate.storage).as_posix()
    )


@pytest.mark.parametrize("fault", ["none", "game log", "prompted transcript"])
def test_report_checks_game_and_prompted_replay(
    runner: run.Run, monkeypatch: pytest.MonkeyPatch, fault: str
) -> None:
    name = save_band_result(runner, monkeypatch)
    replay = kernel.replay
    prompted_raw = (runner.guard.storage / name).read_bytes()

    def fail(raw: bytes) -> kernel.Run:
        if raw == prompted_raw:
            raise ValueError("replay failed")
        return replay(raw)

    if fault == "game log":
        monkeypatch.setattr(kernel, "replay", fail)
    elif fault == "prompted transcript":
        # The kernel replays the same bytes. Only the recalibration changes.
        monkeypatch.setattr(
            simulation, "read_recalibration", Mock(return_value=prompted.Recalibration())
        )

    outcome = runner.execute("report")["payload"]["outcome"]
    text = (runner.guard.root / report.RESULT_PATH).read_text()
    assert outcome["H2"] == "passed"
    assert "- H2: passed\n" in text
    if fault == "none":
        assert outcome["H3"] == "passed"
        assert "- H3: passed\n" in text
        assert f"- prompted transcript {name}: passed\n" in text
    else:
        assert outcome["H3"] == "no verdict"
        assert f"- H3: no verdict\n- H3 replay: {fault} {name}\n" in text
        assert f"- {fault} {name}: failed\n" in text
        assert_comparison_verdicts(text, ["passed", "passed", "no verdict", "no verdict"])


def assert_comparison_verdicts(text: str, expected: list[str]) -> None:
    for title, verdicts in (
        ("Gating comparisons", expected),
        ("Own twin (same comparisons with alone)", expected[::2]),
    ):
        assert f"## {title}\n\nRows marked no verdict" in text
        rows = table_rows(text, title)
        assert [row[-1] for row in rows] == verdicts
        assert all(row[2:-1] == ["1.0", "0.5", "1.5", "0.1", "yes", "yes"] for row in rows)


@pytest.mark.parametrize("terminal", [guard.Outcome.TIME_LIMIT, guard.Outcome.WITHDRAWN])
def test_terminal_report_keeps_partial_scores_without_comparison_verdicts(
    runner: run.Run, monkeypatch: pytest.MonkeyPatch, terminal: guard.Outcome
) -> None:
    name = save_band_result(runner, monkeypatch, terminal, fault="deep nesting")
    runner.execute("report")
    text = (runner.guard.root / report.RESULT_PATH).read_text()
    assert f"- H2: no verdict\n- H3: no verdict\n- H3 replay: game log {name}\n" in text
    assert f"- Run ended: {terminal.value}\n" in text
    assert_comparison_verdicts(text, ["no verdict"] * 4)


@pytest.mark.parametrize("outcome", [guard.Outcome.CAP, guard.Outcome.WITHDRAWN])
def test_terminal_closed_loop_replays_only_recorded_logs(
    registered_runner: run.Run, monkeypatch: pytest.MonkeyPatch, outcome: guard.Outcome
) -> None:
    gate = registered_runner.guard
    monkeypatch.setattr(score, "SIMULATED_GROUPS", 1)
    payload: dict[str, Any] = {}
    store = simulation.Store(gate, payload, lambda: None)
    directory = gate.root / "interaction"
    amounts = registered.read_amounts(directory / "amounts.json", directory / "data-manifest.json")

    def uniform(view: kernel.View) -> Floats:
        return np.full(5, 0.2)

    for cell, game in GAMES.items():
        played = kernel.play(game, [uniform] * game.size, amounts, 13, f"registered|{cell}|0")
        payload["digests"].update(store.record("zoon", cell, (played,)))
    save_prior(
        registered_runner,
        terminal="closed-loop",
        outcome=outcome,
        payloads={"closed-loop": payload},
    )

    registered_runner.execute("report")
    text = (gate.root / report.RESULT_PATH).read_text()
    assert "- H2: no verdict\n- H3: no verdict\n" in text
    assert f"- Run ended: {outcome.value}\n" in text
    assert "missing slot" not in text
    for name in payload["digests"]:
        assert f"- game log {name}: passed\n" in text


@pytest.mark.parametrize(
    ("fault", "relative_path", "detail"),
    [
        ("wrong arm", "alone/2-FE/0.jsonl", ""),
        ("closed prompted", "prompted/2-FE/0.jsonl", ""),
        ("missing", "prompted/2-FE/0.jsonl", " (missing slot)"),
        ("extra", "prompted/2-FE/1.jsonl", " (unexpected slot)"),
        ("duplicate", "prompted/2-FE/00.jsonl", " (duplicate slot)"),
        ("deep nesting", "prompted/2-FE/0.jsonl", ""),
    ],
)
def test_report_rejects_invalid_simulation_slots(
    runner: run.Run, monkeypatch: pytest.MonkeyPatch, fault: str, relative_path: str, detail: str
) -> None:
    save_band_result(runner, monkeypatch, fault=fault)
    if fault == "deep nesting":
        path = runner.guard.directory / "closed-loop" / relative_path
        with pytest.raises(RecursionError):
            kernel.replay(path.read_bytes())
    outcome = runner.execute("report")["payload"]["outcome"]
    assert outcome == {
        "H2": "passed",
        "H3": "no verdict",
        "H3 replay": f"game log run/live/closed-loop/{relative_path}{detail}",
    }


def test_prompted_matches_checks_each_intent(monkeypatch: pytest.MonkeyPatch) -> None:
    game = GAMES["2-FE"]
    monkeypatch.setattr(kernel, "ROUNDS", 3)
    amounts = registered.read_amounts()
    calibration = prompted.Recalibration(1.2, (0.1, 0.2, 0.3, 0.4))
    used = np.array([0.05, 0.1, 0.15, 0.3, 0.4])
    entries: dict[str, clients.Entry] = {}
    keys: dict[tuple[int, int], str] = {}
    response = clients.Response(
        dict(zip(prompted.ANSWERS, used.tolist(), strict=True)), None, "", "decision", 2, 1
    )

    def agent(view: kernel.View) -> Floats:
        request = simulation.decision_request(view)
        key = decisions.request_key(request)
        keys[len(view.history), view.seat] = key
        entries[key] = clients.Entry(key, request, response)
        return calibration.apply(used)

    game_log = kernel.play(game, [agent] * game.size, amounts, 13, "registered|2-FE|0")
    assert len(keys) == len(entries) == kernel.ROUNDS * game.size
    assert report.prompted_matches(game_log, calibration, entries)

    for index, line in enumerate(game_log.log):
        intent = json.loads(line)
        if intent["kind"] != "intent":
            continue
        position = (intent["round"], intent["seat"])
        missing = entries.copy()
        del missing[keys[position]]
        assert not report.prompted_matches(game_log, calibration, missing), position

        returned: list[float] = intent["returned"]
        for component, probability in enumerate(returned):
            for delta, matches in ((5e-13, True), (2e-12, False)):
                changed = returned.copy()
                changed[component] = probability + delta
                log = list(game_log.log)
                log[index] = kernel.encoded({**intent, "returned": changed})
                altered = replace(game_log, log=tuple(log))
                assert report.prompted_matches(altered, calibration, entries) is matches, (
                    position,
                    component,
                    delta,
                )


@pytest.mark.parametrize("fault", ["none", "channel", "peers"])
def test_null_checks_detect_each_interaction(monkeypatch: pytest.MonkeyPatch, fault: str) -> None:
    law = registered.read_fitted()["zoon"]
    amounts = registered.read_amounts()
    monkeypatch.setattr(report, "GAMES", {"2-FE": GAMES["2-FE"]})
    monkeypatch.setattr(score, "SIMULATED_GROUPS", 1)

    def play(
        game: kernel.Game,
        agents: Sequence[kernel.Agent],
        _amounts: kernel.Amounts,
        _seed: int,
        _group: str,
        *,
        open_channel: bool,
    ) -> kernel.Run:
        peers = [
            (seat, agent)
            for seat, agent in enumerate(agents)
            if not isinstance(agent, kernel.Coded)
        ]
        if fault == "channel" and not peers:
            band = int(open_channel)
        elif fault == "peers" and peers:
            seat, peer = peers[0]
            band = int(np.argmax(peer(kernel.View(game, seat, (), open_channel))))
        else:
            band = 0
        log = tuple(
            json.dumps(
                {
                    "kind": "intent",
                    "seat": seat,
                    "band": band,
                    "points": band,
                    "returned": [float(i == band) for i in range(5)],
                }
            )
            for seat in range(game.size)
        )
        return kernel.Run((), log)

    monkeypatch.setattr(kernel, "play", play)
    assert report.null_checks(law, amounts) == {
        "Zero others' weight preserves bands and points": fault != "channel",
        "Replacing peers' play preserves closed-channel probabilities": fault != "peers",
    }


def test_write_report_replaces_an_existing_result(tmp_path: Path) -> None:
    path = tmp_path / report.RESULT_PATH
    path.parent.mkdir(parents=True)
    path.write_bytes(b"stale result")
    steps.Steps.write_report(path, b"current result")
    assert path.read_bytes() == b"current result"


def test_write_report_refuses_a_symlink(tmp_path: Path) -> None:
    target = tmp_path / "other.md"
    target.write_bytes(b"other document")
    path = tmp_path / report.RESULT_PATH
    path.parent.mkdir(parents=True)
    path.symlink_to(target)
    with pytest.raises(clients.GuardRefusal, match="report output cannot use a symlink"):
        steps.Steps.write_report(path, b"current result")
    assert path.is_symlink()
    assert target.read_bytes() == b"other document"


def test_report_repeats_both_null_checks_on_verified_numbers(
    runner: run.Run, monkeypatch: pytest.MonkeyPatch
) -> None:
    checks = {
        "Zero others' weight preserves bands and points": False,
        "Replacing peers' play preserves closed-channel probabilities": True,
    }
    verify = Mock(return_value=checks)
    monkeypatch.setattr(report, "null_checks", verify)
    save_prior(runner, terminal="calibrate")
    runner.execute("report")
    verify.assert_called_once()
    law, amounts = verify.call_args.args
    directory = runner.guard.root / "interaction"
    manifest = directory / "data-manifest.json"
    assert (
        law.numbers.tolist()
        == registered.read_fitted(directory / "fitted.json", manifest)["zoon"].numbers.tolist()
    )
    assert amounts == registered.read_amounts(directory / "amounts.json", manifest)
    text = (runner.guard.root / report.RESULT_PATH).read_text()
    for label, status in zip(checks, ("failed", "passed"), strict=True):
        assert f"- {label}: {status}\n" in text


def table_rows(text: str, title: str) -> list[list[str]]:
    section = text.partition(f"## {title}\n\n")[2].partition("\n## ")[0]
    rows = [line for line in section.splitlines() if line.startswith("| ")]
    return [row[2:-2].split(" | ") for row in rows[2:]]


def test_report_renders_saved_scores_and_provenance_by_value() -> None:
    h2 = {
        "alone": held_out.comparison(np.array([0.0054, -0.0022, 0.0067]), 0.0052),
        "prompted": held_out.comparison(np.array([0.0013, 0.0002, 0.0071]), 0.0053),
    }
    h3 = {
        "alone": held_out.comparison(np.array([0.0031, 0.0001, 0.0043]), 0.0032),
        "prompted": held_out.comparison(np.array([0.0037, 0.0004, 0.0045]), 0.0035),
    }
    reply = f"Wang.\n{Path('/') / 'example' / 'notes'}\nAll details. `"
    repair_reason = f"Restore entry point described in {Path('/') / 'example' / 'repair.md'}"
    states = [
        {
            "step": "calibrate",
            "commit": "a" * 40,
            "status": "completed",
            "transcripts": {"decision": {"digest": "0" * 64}},
            "payload": {
                "calls": 29,
                "input_tokens": 1312,
                "output_tokens": 31,
                "spending": "0.000055104",
                "transcript": {"digest": "1" * 64},
                "answers": {"digest": "2" * 64},
                "fit_requests": "3" * 64,
                "disguise_answers": {"digest": "4" * 64},
                "recalibration": [0.61, -0.62, 0.63, -0.64, 0.65],
                "disguise": {"mean_log_probability_change": -0.12, "mean_total_variation": 0.17},
            },
        },
        {
            "step": "closed-loop",
            "commit": "b" * 40,
            "status": "completed",
            "transcripts": {},
            "payload": {
                "digests": {"bands/2-FE/0.jsonl": "5" * 64},
                "chat_logs": {"chat/2-FE/0.jsonl": "6" * 64},
            },
        },
        {
            "step": "recall",
            "commit": "c" * 40,
            "status": "completed",
            "transcripts": {"chat": {"digest": "7" * 64}},
            "payload": {
                "chat": {
                    "calls": 32,
                    "input_tokens": 21,
                    "output_tokens": 47,
                    "thinking_tokens": 19,
                    "spending": "0.00124",
                    "transcript": {"digest": "8" * 64, "lines": 39},
                },
                "stopped_by": "VERSION",
                "recall": [
                    {
                        "game": "2-FE",
                        "status": "judged",
                        "flagged": True,
                        "line": 17,
                        "entry_digest": "9" * 64,
                        "response": {
                            "text": reply,
                            "version": "gemini-4-carbon-1",
                            "input_tokens": 13,
                            "output_tokens": 11,
                            "thinking_tokens": 7,
                        },
                    },
                    {
                        "game": "4-FE",
                        "status": "not judged: version",
                        "flagged": False,
                        "line": 16,
                        "entry_digest": "a" * 64,
                        "response": {
                            "text": "",
                            "version": "another-version",
                            "input_tokens": 8,
                            "output_tokens": 36,
                            "thinking_tokens": 12,
                        },
                    },
                ],
            },
        },
        {
            "step": "held-out",
            "commit": "d" * 40,
            "status": "completed",
            "transcripts": {},
            "payload": {
                "outcome": {"H2": "failed", "H3": "failed"},
                "h2": h2,
                "h3": h3,
                "below_floor": {"alone": 101, "prompted": 22, "zoon": 33},
                "h2_rescored": {"alone": [0.0, -0.2, 0.9], "prompted": [0.2, -0.1, 0.3]},
                "summaries": {"alone": {"movement": [-0.5, -0.99, 0.19]}},
                "coverage": {"zoon": {"movement": 0.81}, "alone": {"type gap": 0.72}},
                "game_left_out": {
                    "2-FE": {
                        "zoon": -0.71,
                        "alone": -0.73,
                        "difference": 0.74,
                        "committed_difference": -0.75,
                    },
                },
                "against_chance": {
                    "real": [0.91, 0.92, 0.93, 0.94],
                    "chance": [[0.11, 0.12, 0.13, 0.14], [0.21, 0.22, 0.23, 0.24]],
                },
            },
        },
    ]
    record = report.Record(
        "e" * 40,
        {"src/example.py": "100644:" + "b" * 64},
        [
            {
                "number": 1,
                "commit": "f" * 40,
                "reason": repair_reason,
                "files": ["src/example.py"],
                "digest": "c" * 64,
            }
        ],
    )
    text = report.render(
        report.verdicts(states),
        {},
        {},
        states,
        {"zoon": 20, "alone": 18},
        record,
        report.chat_status(states),
    ).decode()
    assert "- H2: failed\n- H3: failed\n" in text
    comparisons = [
        ["H2", "alone", "0.0054", "-0.0022", "0.0067", "0.0052", "yes", "no", "failed"],
        ["H2", "prompted", "0.0013", "0.0002", "0.0071", "0.0053", "no", "yes", "failed"],
        ["H3", "alone", "0.0031", "0.0001", "0.0043", "0.0032", "no", "yes", "failed"],
        ["H3", "prompted", "0.0037", "0.0004", "0.0045", "0.0035", "yes", "yes", "passed"],
    ]
    assert table_rows(text, "Gating comparisons") == comparisons
    assert table_rows(text, "Own twin (same comparisons with alone)") == comparisons[::2]
    assert table_rows(text, "H2 probabilities below the scoring floor") == [
        ["alone", "101"],
        ["prompted", "22"],
        ["zoon", "33"],
    ]
    assert table_rows(text, "H2 rescored with the coded-arm floor") == [
        ["alone", "0.0", "-0.2", "0.9"],
        ["prompted", "0.2", "-0.1", "0.3"],
    ]
    assert (
        "## H3 summary differences\n\n"
        "For each game and replicate, draw n_g - 1 held-out groups with replacement "
        "and 50 of the 100 simulated group numbers without replacement, using the "
        "same draws for every arm. Apply the fixed per-summary game weights and take "
        "the 2.5th and 97.5th percentiles of the differences.\n\n| "
    ) in text
    assert table_rows(text, "H3 summary differences") == [
        ["alone", "movement", "-0.5", "-0.99", "0.19"],
    ]
    assert table_rows(text, "H3 coverage") == [
        ["alone", "type gap", "0.72"],
        ["zoon", "movement", "0.81"],
    ]
    assert table_rows(text, "Game left out") == [["2-FE", "-0.71", "-0.73", "0.74", "-0.75"]]
    assert table_rows(text, "When closeness arises") == [
        ["Observed", "0.91", "0.92", "0.93", "0.94"],
        ["1", "0.11", "0.12", "0.13", "0.14"],
        ["2", "0.21", "0.22", "0.23", "0.24"],
    ]
    assert table_rows(text, "Fitted-number counts") == [
        ["alone", "18"],
        ["chat", "0"],
        ["prompted", "5"],
        ["zoon", "20"],
    ]
    assert table_rows(text, "Recalibration") == [
        ["Beta", "0.61"],
        ["Shift 1", "-0.62"],
        ["Shift 2", "0.63"],
        ["Shift 3", "-0.64"],
        ["Shift 4", "0.65"],
    ]
    assert table_rows(text, "Disguise") == [
        ["mean_log_probability_change", "-0.12"],
        ["mean_total_variation", "0.17"],
    ]
    assert table_rows(text, "Recorded model usage") == [
        ["calibrate", "jev-1.14.0", "29", "1312", "31", "—", "0.000055104"],
        ["recall", "gemini-4-carbon", "32", "21", "47", "19", "0.00124"],
    ]
    assert table_rows(text, "Transcript digests") == [
        ["calibrate", "decision checkpoint", "0" * 64, "—"],
        ["calibrate", "decision transcript", "1" * 64, "—"],
        ["calibrate", "decision answers", "2" * 64, "—"],
        ["calibrate", "decision disguise_answers", "4" * 64, "—"],
        ["calibrate", "decision fit requests", "3" * 64, "—"],
        ["recall", "chat checkpoint", "7" * 64, "—"],
        ["recall", "chat transcript", "8" * 64, "39"],
    ]
    assert table_rows(text, "Game log digests") == [
        ["closed-loop", "bands/2-FE/0.jsonl", "5" * 64],
        ["closed-loop", "chat/2-FE/0.jsonl", "6" * 64],
    ]
    assert table_rows(text, "Commits") == [
        ["Registration", "e" * 40],
        ["calibrate", "a" * 40],
        ["closed-loop", "b" * 40],
        ["recall", "c" * 40],
        ["held-out", "d" * 40],
    ]
    assert table_rows(text, "Repairs") == [
        ["1", "f" * 40, repair_reason, "src/example.py", "c" * 64],
    ]
    assert table_rows(text, "Files differing from registration") == [
        ["src/example.py", "100644:" + "b" * 64],
    ]
    assert "Supervision of the arms is unequal." in text
    assert "Recall stopped by: VERSION\n" in text
    assert (
        "### 2-FE\n\n- Status: judged\n- Flagged: yes\n- Version: gemini-4-carbon-1\n"
        "- Input tokens: 13\n- Output tokens: 11\n- Thinking tokens: 7\n- Transcript line: 17\n"
        f"- Entry digest: {'9' * 64}\n\n```\n{reply}\n```\n"
    ) in text
    assert (
        "### 4-FE\n\n- Status: not judged: version\n- Flagged: no\n- Version: another-version\n"
        "- Input tokens: 8\n- Output tokens: 36\n- Thinking tokens: 12\n- Transcript line: 16\n"
        f"- Entry digest: {'a' * 64}\n\nno reply\n"
    ) in text
    for game in set(GAMES) - {"2-FE", "4-FE"}:
        assert f"### {game}\n\n- Status: not asked\n- Flagged: no\n\nno reply\n" in text


def test_report_keeps_absolute_paths_and_connection_metadata_out_of_output(
    runner: run.Run, monkeypatch: pytest.MonkeyPatch
) -> None:
    gate = runner.guard
    save_prior(runner, terminal="calibrate")
    (gate.root / "src/code.py").write_text("value = 2\n")
    commit(gate.root)
    secret = "dummy-project-for-output-test"
    monkeypatch.setenv("ZOON_VERTEX_PROJECT", secret)
    with pytest.raises(clients.GuardRefusal, match="operator reason contains connection metadata"):
        runner.execute("report", repair=secret)
    assert not (gate.root / report.RESULT_PATH).exists()
    runner.execute("report", repair="Restore entry point")
    text = (gate.root / report.RESULT_PATH).read_text()
    assert str(gate.root) not in text and secret not in text
    assert "Restore entry point" in text
    assert "src/code.py" in text


def test_chat_replay_cannot_change_the_gating_comparisons_or_verdicts(
    runner: run.Run, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    gate = runner.guard
    game = GAMES["2-FE"]
    with gate.lock():
        gate.before("calibrate")
        transcript = runner.steps.transcript(read_only=False)
        session = chat.Session(transcript, chat.StubClient(), budget.Decimal(2544))
        completed = chat.play(game, session, "registered|2-FE|0")
        recall = [asdict(reply) for reply in chat.recall(session)]
        recall[0]["flagged"] = True
        raw = transcript.read_bytes()
        runner.steps.session = session
        chat_record = runner.steps.chat_record()
        assert chat_record["transcript"]["digest"] == guard.digest(raw)
    name = "run/live/closed-loop/chat/2-FE/0.jsonl"
    gating = {
        "alone": {
            "estimate": 0.02,
            "lower": 0.01,
            "upper": 0.03,
            "threshold": score.H2_THRESHOLD,
            "estimate_passes": True,
            "lower_passes": True,
            "verdict": "passed",
        },
        "prompted": {
            "estimate": -0.02,
            "lower": -0.03,
            "upper": -0.01,
            "threshold": score.H2_THRESHOLD,
            "estimate_passes": False,
            "lower_passes": False,
            "verdict": "failed",
        },
    }
    h3 = {arm: {**row, "threshold": score.H3_THRESHOLD} for arm, row in gating.items()}
    save_prior(
        runner,
        payloads={
            "closed-loop": {"chat_logs": {name: guard.digest(completed.bytes)}},
            "recall": {"chat": chat_record, "recall": recall},
            "held-out": {
                "outcome": {"H2": "failed", "H3": "failed"},
                "h2": gating,
                "h3": h3,
                "chat_comparison": [0.25, 0.1, 0.75],
                "coverage": {"chat": {"level": 0.32}},
                "summaries": {"chat": {"level": [1, 2, 3]}},
            },
        },
    )
    copy = shutil.copytree(gate.root, tmp_path / "alternate")
    # The chat log is intentionally absent. Replay uses the transcript and the recorded hash.
    assert not (gate.storage / name).exists()
    baseline = runner.execute("report")
    before = (gate.root / report.RESULT_PATH).read_text()
    assert baseline["payload"]["chat"] == {"status": "usable", "cause": None}
    assert table_rows(before, "Chat comparison") == [
        ["chat", "0.25", "0.1", "0.75", "possibly recalled"]
    ]
    assert table_rows(before, "H3 coverage") == [["chat", "level", "0.32"]]
    assert table_rows(before, "H3 summary differences") == [["chat", "level", "1", "2", "3"]]
    assert table_rows(before, "Saved chat records") == [["recall", "usable", "—", "40", "[]"]]

    broken = run.Run(copy, client=clients.StubClient("decision"))
    monkeypatch.setattr(chat, "rebuild", Mock(side_effect=ValueError("rebuild failed")))
    alternate = broken.execute("report")
    after = (copy / report.RESULT_PATH).read_text()
    assert alternate["payload"]["chat"] == {"status": "unusable", "cause": "REPLAY"}
    assert "- Status: unusable\n- Cause: REPLAY\n" in after
    assert alternate["payload"]["outcome"] == baseline["payload"]["outcome"]
    assert before.split("## Gating comparisons")[0] == after.split("## Gating comparisons")[0]
    assert len(table_rows(before, "Gating comparisons")) == 4
    assert table_rows(after, "Gating comparisons") == table_rows(before, "Gating comparisons")
    assert not table_rows(after, "Chat comparison")
    assert not table_rows(after, "H3 coverage")
    assert not table_rows(after, "H3 summary differences")


def test_terminal_before_recall_labels_chat_not_run(runner: run.Run) -> None:
    ending = {
        "cause": "OPERATOR",
        "step": "closed-loop",
        "reason": "Service unavailable",
        "failure_class": "transport",
        "failure_stage": "generation",
        "last_status": 503,
        "chat_request_failures": 2,
        "answered_decisions": 3,
    }
    prior = {
        "status": "unusable",
        "cause": "OPERATOR",
        "answered_decisions": 3,
        "endings": [ending],
    }
    save_prior(runner, terminal="recall", payloads={"closed-loop": {"chat": prior}})
    runner.execute("report")
    text = (runner.guard.root / report.RESULT_PATH).read_text()
    assert "## Chat arm\n\n- Status: not run\n" in text
    row = table_rows(text, "Saved chat records")
    assert len(row) == 1
    assert row[0][:-1] == ["closed-loop", "unusable", "OPERATOR", "3"]
    assert json.loads(row[0][-1]) == [ending]


def test_all_five_steps_write_the_same_report_from_synthetic_seals(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    root, _ = sealed_repository(tmp_path, monkeypatch)
    (root / ".gitignore").write_bytes((data.REPO / ".gitignore").read_bytes())
    commit(root, "Register report checkout")
    git(root, "tag", "-f", guard.TAG)
    # Retain the registered calculations while shortening the synthetic ensemble.
    monkeypatch.setattr(score, "SIMULATED_GROUPS", 4)
    monkeypatch.setattr(score, "HALF_ENSEMBLE", 2)
    monkeypatch.setattr(score, "h2_interval", partial(score.h2_interval, resamples=24))
    monkeypatch.setattr(score, "h3_interval", partial(score.h3_interval, resamples=24))
    runner = run.Run(
        root,
        client=clients.StubClient("decision"),
        chat_client=chat.StubClient(),
        simulation_groups=4,
    )
    states = [runner.execute(step) for step in guard.ORDER[:-1]]
    assert all(state["status"] == "completed" for state in states)
    held = states[-1]["payload"]
    assert set(held["h2"]) == set(held["h3"]) == {"alone", "prompted"}
    assert held["chat_comparison"] is not None
    monkeypatch.setattr(run, "Run", Mock(return_value=runner))
    assert run.main(["report"]) == 0, capsys.readouterr().err
    path = root / report.RESULT_PATH
    raw = path.read_bytes()
    text = raw.decode()
    assert run.main(["report"]) == 0
    assert path.read_bytes() == raw
    assert str(tmp_path) not in text
    assert "- Status: usable\n" in text
    assert f"- H2: {held['outcome']['H2']}\n- H3: {held['outcome']['H3']}\n" in text
    for name, passed in (
        ("Zero others' weight preserves bands and points", "passed"),
        ("Replacing peers' play preserves closed-channel probabilities", "passed"),
    ):
        assert f"- {name}: {passed}\n" in text
    calibration = states[0]["payload"]
    result = table_rows(text, "Recalibration")
    assert [float(row[-1]) for row in result] == calibration["recalibration"]
    expected: list[list[str]] = []
    for hypothesis in ("h2", "h3"):
        for arm, row in sorted(held[hypothesis].items()):
            expected.append(
                [
                    hypothesis.upper(),
                    arm,
                    str(row["estimate"]),
                    str(row["lower"]),
                    str(row["upper"]),
                    str(row["threshold"]),
                    "yes" if row["estimate_passes"] else "no",
                    "yes" if row["lower_passes"] else "no",
                    row["verdict"],
                ]
            )
    assert table_rows(text, "Gating comparisons") == expected
    closed = states[1]["payload"]
    logs = closed["digests"] | closed["chat_logs"]
    assert table_rows(text, "Game log digests") == [
        ["closed-loop", name, value] for name, value in sorted(logs.items())
    ]
    for name in closed["digests"]:
        assert f"- game log {name}: passed\n" in text
    for name in closed["simulations"]["prompted"]:
        assert f"- prompted transcript {name}: passed\n" in text


def test_closed_channel_null_replaces_every_peer_with_both_extreme_bands(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    law = registered.read_fitted()["zoon"]
    amounts = registered.read_amounts()
    original = kernel.play
    peer_games: list[tuple[str, str, int, bool, tuple[int, ...]]] = []

    def record(
        game: kernel.Game,
        agents: Sequence[kernel.Agent],
        amounts: kernel.Amounts,
        seed: int,
        group: str,
        *,
        open_channel: bool,
    ) -> kernel.Run:
        focal = [seat for seat, agent in enumerate(agents) if isinstance(agent, kernel.Coded)]
        if len(focal) == 1:
            peers = tuple(
                int(np.argmax(agent(kernel.View(game, seat, (), open_channel))))
                for seat, agent in enumerate(agents)
                if seat != focal[0]
            )
            peer_games.append((game.cell, group, focal[0], open_channel, peers))
        return original(game, agents, amounts, seed, group, open_channel=open_channel)

    monkeypatch.setattr(kernel, "play", record)
    checks = report.null_checks(law, amounts)
    assert checks["Replacing peers' play preserves closed-channel probabilities"]
    assert peer_games == [
        (cell, f"registered|{cell}|0", seat, False, (band,) * (game.size - 1))
        for cell, game in sorted(GAMES.items())
        for seat in range(game.size)
        for band in (0, 4)
    ]


@pytest.mark.parametrize("fault", ["storage", "mismatch"])
def test_report_distinguishes_chat_storage_fault_from_replay_mismatch(
    runner: run.Run,
    monkeypatch: pytest.MonkeyPatch,
    fault: str,
) -> None:
    gate = runner.guard
    with gate.lock():
        gate.before("calibrate")
        transcript = runner.steps.transcript(read_only=False)
        session = chat.Session(transcript, chat.StubClient(), budget.Decimal(2544))
        chat_logs = {}
        for cell, game in GAMES.items():
            completed = chat.play(game, session, f"registered|{cell}|0")
            name = f"run/live/closed-loop/chat/{cell}/0.jsonl"
            chat_logs[name] = guard.digest(completed.bytes)
        runner.steps.session = session
        record = runner.steps.chat_record()
    if fault == "mismatch":
        record["transcript"]["digest"] = "1" * 64
    save_prior(
        runner,
        payloads={"closed-loop": {"chat_logs": chat_logs}, "recall": {"chat": record}},
    )

    if fault == "storage":
        original = chat.replay_transcript

        def fail_read(*_: Any) -> bytes:
            raise OSError("unavailable")

        def replay(saved: chat.Transcript, expected: str) -> Any:
            with monkeypatch.context() as patch:
                patch.setattr(Path, "read_bytes", fail_read)
                return original(saved, expected)

        with monkeypatch.context() as patch:
            patch.setattr(chat, "replay_transcript", replay)
            with pytest.raises(chat.StorageInterruption, match="could not be read"):
                runner.execute("report")
        with gate.lock():
            assert gate.state("report") is None
            assert gate.recall_chat_record()["status"] == "usable"
        assert not (gate.root / report.RESULT_PATH).exists()

    result = runner.execute("report")
    assert result["status"] == "completed"
    assert result["payload"]["chat"] == (
        {"status": "usable", "cause": None}
        if fault == "storage"
        else {"status": "unusable", "cause": "REPLAY"}
    )
