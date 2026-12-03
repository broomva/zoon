"""Guarded scoring with synthetic sources and injected decision replies."""

import json
import random
import shutil
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from functools import partial
from itertools import combinations
from math import exp, log
from pathlib import Path
from time import perf_counter
from typing import Any
from unittest.mock import Mock

import numpy as np
import pytest

from tests import synthetic_groups
from tests.test_interaction_seal import ready, sealed_repository
from zoon.interaction import (
    budget,
    chat,
    compare,
    data,
    decisions,
    guard,
    held_out,
    kernel,
    measure,
    person,
    prompted,
    registered,
    report,
    run,
    score,
    simulation,
    steps,
)
from zoon.interaction.games import GAMES, ROUNDS, Game
from zoon.interaction.measure import Floats
from zoon.pilot import clients


def observed_scores(
    driver: steps.Steps, groups: list[data.Group], observed: score.Decisions
) -> score.Decisions:
    return observed


@pytest.fixture(scope="session")
def prepared_repository(tmp_path_factory: pytest.TempPathFactory) -> Path:
    with pytest.MonkeyPatch.context() as patch:
        root, _ = sealed_repository(tmp_path_factory.mktemp("sealed"), patch)
    runner = run.Run(root, client=clients.StubClient("decision"))
    with runner.guard.lock():
        ready(runner.guard, simulation_names=True)
    return root


@pytest.fixture
def runner(prepared_repository: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> run.Run:
    root = shutil.copytree(prepared_repository, tmp_path / "repo")
    monkeypatch.setitem(sys.modules, "matio", synthetic_groups.FakeMatio)
    runner = run.Run(root, client=clients.StubClient("decision"))
    laws = registered.read_fitted()

    def fits(training: Sequence[data.Group]) -> dict[str, person.Person]:
        return laws

    monkeypatch.setattr(registered, "fit", fits)
    return runner


@pytest.fixture
def reduced_intervals(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(score, "h2_interval", partial(score.h2_interval, resamples=24))
    monkeypatch.setattr(score, "h3_interval", partial(score.h3_interval, resamples=24))


@pytest.fixture
def stub_chance(monkeypatch: pytest.MonkeyPatch) -> None:
    summary = {"real": [0.0], "chance": [[0.0]]}
    monkeypatch.setattr(held_out, "against_chance", Mock(return_value=summary))


def test_dispatch_uses_the_guard_and_failure_handler(
    runner: run.Run, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:

    def fail(driver: steps.Steps) -> dict[str, int]:
        assert driver.guard.checked_step == "held-out"
        running = driver.guard.state("held-out")
        assert running is not None and running["status"] == "running"
        driver.payload["diagnostic"] = 7
        raise ValueError("synthetic failure")

    monkeypatch.setattr(steps.Steps, "held_out", fail)

    def construct(**kwargs: object) -> run.Run:
        return runner

    monkeypatch.setattr(run, "Run", construct)
    assert run.main(["held-out"]) == 1
    assert capsys.readouterr().err == "ValueError: synthetic failure\n"
    path = runner.guard.directory / "held-out.json"
    state = json.loads(path.read_bytes())
    assert state["status"] == "interrupted"
    assert state["payload"]["diagnostic"] == 7

    def complete(driver: steps.Steps) -> dict[str, int]:
        return {"diagnostic": 8}

    monkeypatch.setattr(steps.Steps, "held_out", complete)
    assert run.main(["held-out"]) == 0
    assert "held-out = completed" in capsys.readouterr().out
    assert json.loads(path.read_bytes())["payload"]["diagnostic"] == 8
    assert run.main(["held-out"]) == 1
    assert "completed calling step cannot be repeated" in capsys.readouterr().err


@pytest.mark.parametrize("fault", ["record", "reader"])
def test_seal_runs_under_the_lock_once_and_distinguishes_reader_faults(
    runner: run.Run, monkeypatch: pytest.MonkeyPatch, fault: str
) -> None:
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


def test_coded_comparison_is_saved_before_open_loop(
    runner: run.Run, monkeypatch: pytest.MonkeyPatch, reduced_intervals: None
) -> None:

    def open_loop(
        driver: steps.Steps, groups: list[data.Group], observed: score.Decisions
    ) -> score.Decisions:
        assert len(groups) == 143
        assert len(observed.chosen) == 7000
        running = driver.guard.state("held-out")
        assert running is not None
        assert set(running["payload"]["h2"]) == {"alone"}
        alone = running["payload"]["h2"]["alone"]
        coded = held_out.coded_scores(driver.guard, groups)
        expected = float((coded["zoon"].logs() - coded["alone"].logs()).mean())
        assert alone["estimate"] == pytest.approx(expected)
        assert alone["lower"] <= alone["upper"]
        assert alone["threshold"] == score.H2_THRESHOLD
        assert alone["estimate_passes"] is (alone["estimate"] >= score.H2_THRESHOLD)
        assert alone["lower_passes"] is (alone["lower"] > 0)
        payload = running["payload"]
        assert payload["below_floor"] == {
            arm: result.raised_choices for arm, result in coded.items()
        }
        rescored = coded["zoon"].logs(person.FLOOR) - coded["alone"].logs(person.FLOOR)
        rescored_means = score.group_means(rescored[:, None], observed.group, groups)
        assert (
            payload["h2_rescored"]["alone"]
            == score.h2_interval(rescored_means, groups).table()[0].tolist()
        )
        assert set(payload["game_left_out"]) == set(GAMES)
        real, chance = measure.against_chance(groups)
        assert payload["against_chance"] == {"real": real.tolist(), "chance": chance.tolist()}
        raise ValueError("open-loop interruption")

    monkeypatch.setattr(steps.Steps, "open_loop", open_loop)
    with pytest.raises(ValueError, match="open-loop interruption"):
        runner.execute("held-out")
    result = json.loads((runner.guard.directory / "held-out.json").read_bytes())
    assert result["status"] == "interrupted"
    assert set(result["payload"]["h2"]) == {"alone"}


def test_open_loop_reuses_closed_loop_answers_in_coded_order(tmp_path: Path) -> None:
    calls: list[bytes] = []

    class Replies(clients.StubClient):
        def ask(self, request: clients.Request) -> clients.Response:
            calls.append(clients.canonical(request))
            return super().ask(request)

    session = decisions.Session(
        tmp_path, Replies("decision"), budget.DECISION_CAP, {"mode": "live"}
    )
    groups = [
        data.Group("2-FE", "0", ((0, 1), (2, 0))),
        data.Group("2-FE", "1", ((1, 0), (0, 2))),
    ]
    law = registered.read_fitted()["zoon"]
    coded = score.coded(law, groups)
    recalibration = prompted.Recalibration(1.7, (0.5, -0.4, 0.1, 0.2))
    view = prompted.training_view(groups[0], 0, 1)
    closed = simulation.Prompted(session, recalibration)(view)
    reused = calls[0]

    actual = held_out.prompted_scores(groups, coded, session, recalibration)
    assert calls.count(reused) == 1
    assert len(calls) == 6
    assert np.array_equal(actual.group, coded.group)
    assert np.array_equal(actual.chosen, coded.chosen)
    np.testing.assert_allclose(actual.probabilities[0], closed)
    np.testing.assert_allclose(actual.probabilities[4], closed)
    for i, group in enumerate(groups):
        for r in range(1, 3):
            for seat in range(2):
                request = prompted.request(prompted.training_view(group, seat, r))
                response = clients.StubClient("decision").ask(request)
                expected = recalibration.apply(
                    np.array([response.probabilities[answer] for answer in prompted.ANSWERS])
                )
                np.testing.assert_allclose(
                    actual.probabilities[4 * i + 2 * (r - 1) + seat], expected
                )


@pytest.mark.parametrize("check", ["resume", "complete"])
@pytest.mark.parametrize("seconds", [-1, 0, 1])
def test_time_limit_keeps_first_start_and_saved_scores(
    runner: run.Run, monkeypatch: pytest.MonkeyPatch, check: str, seconds: int
) -> None:
    started = datetime(2026, 1, 1, tzinfo=UTC)
    boundary = started + timedelta(days=30, seconds=seconds)
    now = started
    runner.steps.clock = lambda: now
    attempts = 0

    def body(driver: steps.Steps) -> dict[str, object]:
        nonlocal now, attempts
        attempts += 1
        if attempts == 1:
            driver.payload["h2"] = {"alone": {"estimate": 0.1}}
            driver.save()
            raise ValueError("interrupted")
        if check == "complete":
            now = boundary
        return {"h2": {"prompted": {"estimate": 0.2}}}

    monkeypatch.setattr(steps.Steps, "held_out", body)
    with pytest.raises(ValueError, match="interrupted"):
        runner.execute("held-out")
    if check == "resume":
        now = boundary
    state = runner.execute("held-out")
    assert state["payload"]["first_started"] == started.isoformat()
    expires = seconds == 1
    assert state["status"] == ("terminal" if expires else "completed")
    if expires:
        assert state["payload"]["outcome"] == {
            "H2": "no verdict",
            "H3": "no verdict",
            "reason": "TIME_LIMIT",
        }
    else:
        assert "outcome" not in state["payload"]
    if expires and check == "resume":
        assert attempts == 1
        assert state["payload"]["h2"]["alone"]["estimate"] == 0.1
    else:
        assert attempts == 2
        assert state["payload"]["h2"]["prompted"]["estimate"] == 0.2
    with runner.guard.lock():
        runner.guard.before("report")


def test_report_requires_held_out_to_record_the_time_limit(
    runner: run.Run, monkeypatch: pytest.MonkeyPatch
) -> None:
    started = datetime(2026, 1, 1, tzinfo=UTC)
    now = started
    runner.steps.clock = lambda: now
    saved = held_out.comparison(np.array([0.023, -0.014, 0.037]), score.H2_THRESHOLD)

    def interrupted(driver: steps.Steps) -> dict[str, object]:
        assert now == started, "expired scoring must not restart"
        driver.payload["h2"] = {"alone": saved}
        driver.save()
        raise ValueError("synthetic interruption")

    monkeypatch.setattr(steps.Steps, "held_out", interrupted)
    with pytest.raises(ValueError, match="synthetic interruption"):
        runner.execute("held-out")
    now += timedelta(days=30, seconds=1)

    result = runner.guard.root / report.RESULT_PATH
    with pytest.raises(clients.GuardRefusal, match="report requires completed steps"):
        runner.execute("report")
    assert not result.exists()

    terminal = runner.execute("held-out")
    assert terminal["status"] == "terminal"
    assert terminal["reason"] == guard.Outcome.TIME_LIMIT.value
    assert terminal["payload"]["h2"] == {"alone": saved}
    assert terminal["payload"]["outcome"] == {
        "H2": "no verdict",
        "H3": "no verdict",
        "reason": "TIME_LIMIT",
    }

    assert runner.execute("report")["status"] == "completed"
    text = result.read_text()
    assert "- H2: no verdict\n- H3: no verdict\n" in text
    assert f"- Run ended: {guard.Outcome.TIME_LIMIT.value}" in text
    assert "| H2 | alone | 0.023 | -0.014 | 0.037 | 0.0052 | yes | no | no verdict |" in text


def test_held_out_normalizes_injected_local_clock(
    runner: run.Run, monkeypatch: pytest.MonkeyPatch
) -> None:
    started = datetime(2026, 1, 1, tzinfo=UTC)
    local_time = started.astimezone().replace(tzinfo=None)
    runner.steps.clock = lambda: local_time
    monkeypatch.setattr(steps.Steps, "held_out", Mock(return_value={}))
    state = runner.execute("held-out")
    assert state["status"] == "completed"
    assert state["payload"]["first_started"] == started.isoformat()


def test_ensemble_is_indexed_by_simulated_group_number() -> None:
    names = sorted(f"{cell}/{n}.jsonl" for cell in GAMES for n in range(100))

    def rebuild(name: str, cell: str, number: int) -> kernel.Run:
        index = int(Path(name).stem)
        cap = min(GAMES[cell].endowments)
        return kernel.Run(((index % (cap + 1),) * GAMES[cell].size,) * 20, ())

    with pytest.raises(ValueError, match="registered ensemble size"):
        held_out.ensemble(names[:-1], rebuild)
    result = held_out.ensemble(names, rebuild)
    for cell, values in result.items():
        expected = [rebuild(f"{cell}/{n}.jsonl", cell, n) for n in range(100)]
        np.testing.assert_allclose(
            values, [compare.summaries(game.rounds, GAMES[cell]) for game in expected]
        )


def test_chat_game_rebuild_uses_verified_transcript_and_saved_digest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    game = GAMES["2-FE"]
    transcript = chat.Transcript(tmp_path, chat.RunIdentity("a" * 40, "live"), read_only=False)
    session = chat.Session(transcript, chat.StubClient())
    log = chat.play(game, session, "registered|2-FE|0")
    name = "closed-loop/chat/2-FE/0.jsonl"
    record = {"digest": transcript.digest(), "lines": len(transcript.entries) + 1}

    def select_game(
        names: tuple[str, ...], rebuild: Callable[[str, str, int], kernel.Run]
    ) -> dict[str, Floats]:
        assert names == (name,)
        rebuilt = rebuild(name, "2-FE", 0)
        assert rebuilt.bytes == log.bytes
        return {game.cell: compare.summaries(rebuilt.rounds, game)}

    monkeypatch.setattr(held_out, "ensemble", select_game)
    assert game.cell in held_out.chat_ensemble(transcript, record, {name: guard.digest(log.bytes)})
    with pytest.raises(chat.Unusable, match="failed replay"):
        held_out.chat_ensemble(transcript, record, {name: "0" * 64})
    with pytest.raises(chat.Unusable, match="failed replay"):
        held_out.chat_ensemble(
            transcript, {**record, "digest": "0" * 64}, {name: guard.digest(log.bytes)}
        )


def test_chat_ending_does_not_change_either_hypothesis(
    runner: run.Run, monkeypatch: pytest.MonkeyPatch, reduced_intervals: None, stub_chance: None
) -> None:
    observations: list[str] = []
    values = {
        cell: np.tile(compare.summaries(((0,) * game.size,) * 20, game), (100, 1))
        for cell, game in GAMES.items()
    }

    def read_chat(gate: guard.Guard) -> dict[str, object]:
        cause = "REPLIES" if mode == "unusable" else None
        return {
            "status": "unusable" if cause else "usable",
            "cause": cause,
            "endings": [],
            "transcript": {},
        }

    def rebuild(
        transcript: chat.Transcript, record: dict[str, Any], logs: dict[str, str]
    ) -> dict[str, Floats]:
        observations.append(mode)
        if mode == "failed":
            raise chat.Unusable(chat.Cause.REPLAY)
        return values

    def fail_after_scoring(
        self: steps.Steps, groups: list[data.Group], observed: score.Decisions
    ) -> score.Decisions:
        if mode == "failed":
            raise ValueError("open loop stopped")
        return observed

    monkeypatch.setattr(guard.Guard, "recall_chat_record", read_chat)

    def band_ensembles(
        store: simulation.Store, payload: dict[str, Any]
    ) -> dict[str, dict[str, Floats]]:
        return {arm: values for arm in ("zoon", "alone", "prompted")}

    monkeypatch.setattr(held_out, "band_ensembles", band_ensembles)
    monkeypatch.setattr(held_out, "chat_ensemble", rebuild)
    monkeypatch.setattr(steps.Steps, "open_loop", fail_after_scoring)
    mode = "usable"
    result = runner.execute("held-out")["payload"]
    baseline = {key: result[key] for key in ("h2", "h3", "outcome")}
    assert result["chat_comparison"] is not None
    assert len(result["h3"]) == 2
    state_path = runner.guard.directory / "held-out.json"

    for mode in ("unusable", "failed"):
        state_path.unlink()
        if mode == "failed":
            with pytest.raises(ValueError, match="open loop stopped"):
                runner.execute("held-out")
            interrupted = json.loads(state_path.read_bytes())["payload"]
            assert interrupted["chat_endings"] == [{"step": "held-out", "cause": "REPLAY"}]
            monkeypatch.setattr(steps.Steps, "open_loop", observed_scores)
        result = runner.execute("held-out")["payload"]
        assert {key: result[key] for key in baseline} == baseline
        assert result["chat_comparison"] is None
        assert result["chat"]["cause"] == ("REPLIES" if mode == "unusable" else "REPLAY")
    assert observations == ["usable", "failed"]


def test_coverage_is_inclusive_and_omits_undefined_values() -> None:
    grid = np.arange(101, dtype=float)
    simulated = np.column_stack((grid, grid, np.full_like(grid, np.nan)))
    observed = np.array([[5, 95, np.nan], [4, 96, np.nan]])
    np.testing.assert_equal(compare.coverage(observed, simulated), [[1, 1, np.nan], [0, 0, np.nan]])


def test_held_out_stub_is_refused_before_guarding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def refuse_constructor(**kwargs: object) -> run.Run:
        raise AssertionError("stub attempted to construct the runner")

    runner = run.Run(tmp_path, stub=True)
    monkeypatch.setattr(run, "Run", refuse_constructor)
    assert run.main(["held-out", "--stub"]) == 1
    error = capsys.readouterr().err
    assert error == "GuardRefusal: held-out is unavailable in stub mode\n"
    with pytest.raises(clients.GuardRefusal, match="held-out is unavailable in stub mode"):
        runner.execute("held-out")
    assert not runner.guard.directory.exists()


@pytest.fixture(scope="session")
def full_ensemble(tmp_path_factory: pytest.TempPathFactory) -> Path:
    home = tmp_path_factory.mktemp("synthetic")
    start = perf_counter()

    def repeated_history(rng: random.Random, cell: str) -> data.Rounds:
        stream = random.Random(cell)
        return tuple(
            tuple(stream.randint(0, endowment) for endowment in GAMES[cell].endowments)
            for _ in range(ROUNDS)
        )

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(synthetic_groups, "_rounds", repeated_history)
        root, _ = sealed_repository(home, patch)

    runner = run.Run(root, client=clients.StubClient("decision"))
    gate = runner.guard
    directory = root / "interaction"
    laws = registered.read_fitted(directory / "fitted.json", directory / "data-manifest.json")
    table = registered.read_amounts(directory / "amounts.json", directory / "data-manifest.json")
    amounts = kernel.Amounts({key: values[:1] for key, values in table.rows.items()})
    saved: dict[str, Any] = {}
    now = perf_counter()

    def probability(view: kernel.View) -> Floats:
        return np.full(5, 0.2)

    with gate.lock():
        gate.before("calibrate")
        numbers = [2.7, 0.5, -0.4, 0.1, 0.2]
        gate.save(
            "calibrate", {"recalibration": numbers}, families=("decision",), status="completed"
        )
        gate.before("closed-loop")
        store = simulation.Store(gate, saved, lambda: None)
        agents: dict[str, kernel.Agent] = {
            **{arm: kernel.Coded(law) for arm, law in laws.items()},
            "prompted": probability,
        }
        for arm, agent in agents.items():
            simulated = score.simulate(agent, amounts, open_channel=arm != "alone")
            outputs: dict[str, str] = {}
            for cell, games in simulated.logs.items():
                outputs.update(store.record(arm, cell, games))
            saved["digests"].update(outputs)
            saved["simulations"][arm] = sorted(outputs)
        gate.save("closed-loop", saved, families=("decision", "chat"), status="completed")
        gate.before("recall")
        gate.save(
            "recall",
            {"chat": {"status": "unusable", "cause": "WITHDRAWN", "endings": []}},
            families=("decision", "chat"),
            status="completed",
        )
    print(
        f"Prepared 2,400 simulation logs in {perf_counter() - now:.1f}s "
        f"({perf_counter() - start:.1f}s with the seal)."
    )
    return root


def test_full_held_out_run_resumes_with_scores_and_registered_ensembles(
    full_ensemble: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    reduced_intervals: None,
    stub_chance: None,
) -> None:
    start = perf_counter()
    root = shutil.copytree(full_ensemble, tmp_path / "repo")
    monkeypatch.setitem(sys.modules, "matio", synthetic_groups.FakeMatio)
    seen: list[bytes] = []
    receipts: dict[bytes, clients.Response] = {}
    fitted_games: list[set[str]] = []
    original_fit = registered.fit

    def fit(training: Sequence[data.Group]) -> dict[str, person.Person]:
        fitted_games.append({group.cell for group in training})
        return original_fit(training)

    monkeypatch.setattr(registered, "fit", fit)

    class Replies(clients.StubClient):
        def ask(self, request: clients.Request) -> clients.Response:
            key = clients.canonical(request)
            if len(seen) == 7:
                seen.append(key)
                raise clients.StepFailure("reply unavailable")
            seen.append(key)
            response = super().ask(request)
            receipts[key] = response
            return response

    client = Replies("decision")
    runner = run.Run(root, client=client)
    observed: list[data.Group] = []
    original_reader = data.open_held_out

    def reader(permit: object) -> list[data.Group]:
        result = original_reader(permit)
        observed.extend(result)
        return result

    monkeypatch.setattr(data, "open_held_out", reader)
    with pytest.raises(clients.StepFailure, match="reply unavailable"):
        runner.execute("held-out")
    path = runner.guard.directory / "held-out.json"
    interrupted = json.loads(path.read_bytes())["payload"]
    assert len(observed) == 143
    assert interrupted["calls"] == 7
    assert set(interrupted["h2"]) == {"alone"}
    assert set(interrupted["h3"]) == {"alone", "prompted"}
    assert set(interrupted["coverage"]) == {"zoon", "alone", "prompted"}
    assert set(interrupted["game_left_out"]) == set(GAMES)
    assert set(interrupted["below_floor"]) == {"zoon", "alone"}
    assert "outcome" not in interrupted

    # A new driver and a new client admission must use the recorded replies.
    resumed = run.Run(root, client=client)
    state = resumed.execute("held-out")
    result = state["payload"]
    assert state["status"] == "completed"
    assert observed[:143] == observed[143:]
    assert result["first_started"] == interrupted["first_started"]
    assert set(result["outcome"]) == {"H2", "H3"}
    assert result["h3"] == interrupted["h3"]
    assert result["summaries"] == interrupted["summaries"]
    assert set(result["h2"]) == {"alone", "prompted"}
    assert set(result["h2_rescored"]) == {"alone", "prompted"}
    assert set(result["below_floor"]) == {"zoon", "alone", "prompted"}
    assert all(seen.count(key) == 1 for key in seen[:7])
    assert seen.count(seen[7]) == 2
    assert fitted_games == [set(GAMES) - {cell} for cell in sorted(GAMES)] * 2

    counts = {cell: 0 for cell in GAMES}
    first_group: dict[str, data.Group] = {}
    for group in observed[:143]:
        counts[group.cell] += 1
        first_group.setdefault(group.cell, group)
    recalibration = prompted.Recalibration(2.7, (0.5, -0.4, 0.1, 0.2))
    below = 0
    for cell, group in first_group.items():
        game = GAMES[cell]
        for r, row in enumerate(group.rounds, 1):
            for seat, points in enumerate(row):
                view = prompted.training_view(group, seat, r)
                receipt = receipts[clients.canonical(prompted.request(view))]
                probabilities = np.array([receipt.probabilities[a] for a in prompted.ANSWERS])
                chosen = measure.band(points, game.endowments[seat])
                if recalibration.apply(probabilities)[chosen] < score.SCORING_FLOOR:
                    below += counts[cell]
    assert result["below_floor"]["prompted"] == below
    print(f"Interrupted and resumed the full guarded step in {perf_counter() - start:.1f}s.")


# Small paired scoring case with independently computed expectations.
SMALL_REPLICATES = 17
BANDS = ("zoon", "alone", "prompted")


def small_groups() -> list[data.Group]:
    stream = random.Random(843)
    groups: list[data.Group] = []
    for cell, game in GAMES.items():
        for i in range(2 + (game.size == 4)):
            rows = tuple(
                tuple(stream.randint(0, endowment) * i // 2 for endowment in game.endowments)
                for _ in range(20)
            )
            groups.append(data.Group(cell, str(i), rows))
    stream.shuffle(groups)
    return groups


def literal_summaries(group: data.Group) -> list[float]:
    game = GAMES[group.cell]
    shares = [
        [points / endowment for points, endowment in zip(row, game.endowments, strict=True)]
        for row in group.rounds
    ]
    seats = game.size
    pairs = list(combinations(range(seats), 2))
    level = sum(map(sum, shares)) / (20 * seats)
    apart = sum(abs(row[i] - row[j]) for row in shares for i, j in pairs) / (20 * len(pairs))
    trend = (sum(map(sum, shares[-5:])) - sum(map(sum, shares[:5]))) / (5 * seats)
    movement = sum(
        abs(shares[r][seat] - shares[r - 1][seat]) for r in range(1, 20) for seat in range(seats)
    ) / (19 * seats)
    half = seats // 2
    gap = (
        float("nan")
        if group.cell in ("2-FE", "4-FE")
        else sum(sum(row[:half]) - sum(row[half:]) for row in shares) / (20 * half)
    )
    return [level, apart, trend, movement, gap]


def literal_log(probabilities: Sequence[float], chosen: int, floor: float) -> float:
    weights = [max(floor, value) for value in probabilities]
    return log(weights[chosen] / sum(weights))


def literal_h2(
    groups: Sequence[data.Group],
    left: score.Decisions,
    right: score.Decisions,
    left_floor: float = 0.005,
    right_floor: float = 0.005,
) -> list[float]:
    rng = np.random.default_rng(20261120)
    count = len(left.chosen)
    means: dict[int, float] = {}
    for i in range(len(groups)):
        rows = [
            literal_log(a.tolist(), int(choice), left_floor)
            - literal_log(b.tolist(), int(choice), right_floor)
            for group, choice, a, b in zip(
                left.group, left.chosen, left.probabilities, right.probabilities, strict=True
            )
            if group == i
        ]
        means[i] = sum(rows) / len(rows)
    estimate = 0.0
    values = [0.0] * SMALL_REPLICATES
    for cell in sorted(GAMES):
        ordered = sorted(
            (i for i, g in enumerate(groups) if g.cell == cell), key=lambda i: groups[i].index
        )
        n = len(ordered)
        weight = n * 20 * GAMES[cell].size / count
        estimate += weight * sum(means[i] for i in ordered) / n
        draws = rng.integers(0, n, size=(SMALL_REPLICATES, n - 1))
        for r, selection in enumerate(draws):
            values[r] += weight * sum(means[ordered[i]] for i in selection) / (n - 1)
    return [estimate, *np.percentile(values, [2.5, 97.5]).tolist()]


def literal_h3(
    groups: Sequence[data.Group],
    zoon: Mapping[str, Floats],
    other: Mapping[str, Floats],
) -> list[float]:
    def fair(values: list[float], actual: list[float]) -> float:
        n = len(values)
        distance = sum(abs(x - y) for x in values for y in actual) / (n * len(actual))
        pairs = sum(abs(x - y) for x, y in combinations(values, 2))
        return distance - pairs / (n * (n - 1))

    rng = np.random.default_rng(20261120)
    defined = sum(g.cell not in ("2-FE", "4-FE") for g in groups)
    totals = [0.0] * (SMALL_REPLICATES + 1)
    for cell in sorted(GAMES):
        observed = [
            literal_summaries(g) for g in sorted(groups, key=lambda g: g.index) if g.cell == cell
        ]
        n = len(observed)
        humans = rng.integers(0, n, size=(SMALL_REPLICATES, n - 1)).tolist()
        halves = [rng.permutation(100)[:50].tolist() for _ in humans]
        for r, (human, simulated) in enumerate(
            zip([list(range(n)), *humans], [list(range(100)), *halves], strict=True)
        ):
            for s in range(4 if cell in ("2-FE", "4-FE") else 5):
                actual = [observed[i][s] for i in human]
                difference = fair(other[cell][simulated, s].tolist(), actual) - fair(
                    zoon[cell][simulated, s].tolist(), actual
                )
                totals[r] += difference * n / (defined if s == 4 else len(groups)) / 5
    return [totals[0], *np.percentile(totals[1:], [2.5, 97.5]).tolist()]


def small_decisions(groups: Sequence[data.Group]) -> dict[str, score.Decisions]:
    identity: list[int] = []
    chosen: list[int] = []
    for i, group in enumerate(groups):
        for row in group.rounds:
            for points, endowment in zip(row, GAMES[group.cell].endowments, strict=True):
                identity.append(i)
                chosen.append(measure.band(points, endowment))
    result: dict[str, score.Decisions] = {}
    for arm, center, sparse in zip(BANDS, (0.45, 0.23, 0.75), (2, 5, 9), strict=True):
        rows: list[list[float]] = []
        rare = 0.012 if arm == "prompted" else 0.001
        for i, band in enumerate(chosen):
            probability = rare if i < sparse else center + 0.01 * (identity[i] % 5)
            row = [(1 - probability) / 4] * 5
            row[band] = probability
            rows.append(row)
        result[arm] = score.Decisions(np.array(identity), np.array(chosen), np.array(rows))
    return result


def literal_coverage(
    groups: Sequence[data.Group], ensemble: Mapping[str, Floats]
) -> dict[str, float]:
    hits: list[list[bool]] = [[] for _ in range(5)]
    for group in groups:
        for i, observed in enumerate(literal_summaries(group)):
            if i == 4 and group.cell in ("2-FE", "4-FE"):
                continue
            lower, upper = np.percentile(ensemble[group.cell][:, i], [5, 95])
            hits[i].append(bool(lower <= observed <= upper))
    return {
        name: sum(flags) / len(flags) for name, flags in zip(compare.SUMMARIES, hits, strict=True)
    }


def literal_law_score(law: person.Person, groups: Sequence[data.Group]) -> float:
    logs: list[float] = []
    for group in groups:
        game = GAMES[group.cell]
        states = [person.State() for _ in game.endowments]
        for row in group.rounds:
            for seat, points in enumerate(row):
                distribution = law.probabilities(game, seat, states[seat])
                choice = measure.band(points, game.endowments[seat])
                logs.append(literal_log(distribution.tolist(), choice, 0.005))
            states = [law.update(state, game, seat, row) for seat, state in enumerate(states)]
    return sum(logs) / len(logs)


def test_held_out_comparisons_match_registered_values(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    groups = small_groups()
    coded = small_decisions(groups)
    ensembles: dict[str, dict[str, Floats]] = {arm: {} for arm in BANDS}
    for cell in GAMES:
        rows = np.array([literal_summaries(g) for g in groups if g.cell == cell])
        for arm, shift in zip(BANDS, (0.04, 0.4, 0.0), strict=True):
            spread = np.linspace(-0.008, 0.008, 100)[:, None]
            ensembles[arm][cell] = rows[np.arange(100) % len(rows)] + shift + spread

    runner = run.Run(tmp_path, client=clients.StubClient("decision"))
    driver = runner.steps
    driver.prior_chat = {"status": "unusable"}
    monkeypatch.setattr(driver.guard, "state", Mock(return_value={"payload": {}}))
    monkeypatch.setattr(driver, "save", lambda: None)
    returned = coded["prompted"]
    responses = [
        clients.Response(dict(zip(prompted.ANSWERS, row.tolist(), strict=True)), None, "", "", 0, 0)
        for row in returned.probabilities
    ]
    driver.decision = decisions.Session(
        tmp_path, runner.client, budget.DECISION_CAP, {"mode": "live"}
    )
    monkeypatch.setattr(driver.decision, "ask_many", Mock(return_value=responses))
    shifts = (0.1, -0.2, 0.0, 0.3)
    monkeypatch.setattr(
        simulation, "read_recalibration", Mock(return_value=prompted.Recalibration(1.5, shifts))
    )
    reweighted: list[list[float]] = []
    for row in returned.probabilities.tolist():
        floor = [max(0.005, value) for value in row]
        adjusted = [
            (value / sum(floor)) ** 1.5 * exp(shift)
            for value, shift in zip(floor, (*shifts, -sum(shifts)), strict=True)
        ]
        reweighted.append([value / sum(adjusted) for value in adjusted])
    coded["prompted"] = score.Decisions(returned.group, returned.chosen, np.array(reweighted))
    monkeypatch.setattr(held_out, "read_groups", Mock(return_value=groups))
    monkeypatch.setattr(
        held_out,
        "coded_scores",
        Mock(return_value={arm: coded[arm] for arm in ("zoon", "alone")}),
    )
    monkeypatch.setattr(held_out, "band_ensembles", Mock(return_value=ensembles))
    training = [
        data.Group(group.cell, "training", group.rounds) for group in groups if group.index == "1"
    ]
    monkeypatch.setattr(data, "load", Mock(return_value=training))
    fit_inputs: list[list[data.Group]] = []
    fitted_laws = registered.read_fitted()

    def fit(selected: Sequence[data.Group]) -> dict[str, person.Person]:
        fit_inputs.append(list(selected))
        return fitted_laws

    monkeypatch.setattr(registered, "fit", fit)
    monkeypatch.setattr(held_out, "against_chance", Mock(return_value={}))

    h2_interval, h3_interval = score.h2_interval, score.h3_interval

    def paired_scores(differences: Floats, groups: Sequence[data.Group]) -> score.Interval:
        return h2_interval(differences, groups, SMALL_REPLICATES)

    def ensemble_scores(
        groups: Sequence[data.Group], arms: Mapping[str, Mapping[str, Floats]]
    ) -> dict[str, score.Interval]:
        return h3_interval(groups, arms, SMALL_REPLICATES)

    monkeypatch.setattr(score, "h2_interval", paired_scores)
    monkeypatch.setattr(score, "h3_interval", ensemble_scores)
    completed = driver.held_out()
    assert isinstance(completed, dict)
    payload = {**driver.payload, **completed}
    for arm in ("alone", "prompted"):
        expected = (
            literal_h2(groups, coded["zoon"], coded[arm]),
            literal_h3(groups, ensembles["zoon"], ensembles[arm]),
        )
        for key, threshold, row in zip(("h2", "h3"), (0.0052, 0.0031), expected, strict=True):
            result = payload[key][arm]
            assert [result["estimate"], result["lower"], result["upper"]] == pytest.approx(row)
            assert (result["estimate"] > 0) is (arm == "alone")
            assert result["threshold"] == threshold
            assert result["estimate_passes"] is (row[0] >= threshold)
            assert result["lower_passes"] is (row[1] > 0)
            assert result["verdict"] == ("passed" if arm == "alone" else "failed")
    assert payload["outcome"] == {"H2": "failed", "H3": "failed"}

    for arm, floor in (("alone", 1e-9), ("prompted", 0.005)):
        rescored = literal_h2(groups, coded["zoon"], coded[arm], 1e-9, floor)
        assert payload["h2_rescored"][arm] == pytest.approx(rescored)
    assert payload["below_floor"] == {
        arm: sum(
            row[choice] < 0.005
            for row, choice in zip(
                values.probabilities.tolist(), values.chosen.tolist(), strict=True
            )
        )
        for arm, values in coded.items()
    }
    assert payload["below_floor"] == {"zoon": 2, "alone": 5, "prompted": 9}
    for arm, ensemble in ensembles.items():
        assert payload["coverage"][arm] == pytest.approx(literal_coverage(groups, ensemble))

    assert fit_inputs == [
        [group for group in training if group.cell != cell] for cell in sorted(GAMES)
    ]
    for cell in GAMES:
        omitted = [group for group in groups if group.cell == cell]
        expected = {arm: literal_law_score(law, omitted) for arm, law in fitted_laws.items()}
        differences = [
            literal_log(left, choice, 0.005) - literal_log(right, choice, 0.005)
            for i, choice, left, right in zip(
                coded["zoon"].group.tolist(),
                coded["zoon"].chosen.tolist(),
                coded["zoon"].probabilities.tolist(),
                coded["alone"].probabilities.tolist(),
                strict=True,
            )
            if groups[int(i)].cell == cell
        ]
        assert payload["game_left_out"][cell] == pytest.approx(
            {
                **expected,
                "difference": expected["zoon"] - expected["alone"],
                "committed_difference": sum(differences) / len(differences),
            }
        )


@pytest.mark.parametrize("threshold", [0.0052, 0.0031])
def test_held_out_comparison_includes_threshold_and_excludes_zero(threshold: float) -> None:
    at_threshold = held_out.comparison(np.array([threshold, 0.001, 0.01]), threshold)
    assert at_threshold["estimate_passes"] is True
    assert at_threshold["lower_passes"] is True
    assert at_threshold["verdict"] == "passed"
    at_zero = held_out.comparison(np.array([threshold, 0.0, 0.01]), threshold)
    assert at_zero["estimate_passes"] is True
    assert at_zero["lower_passes"] is False
    assert at_zero["verdict"] == "failed"
    below = held_out.comparison(np.array([np.nextafter(threshold, 0.0), 0.001, 0.01]), threshold)
    assert below["estimate_passes"] is False
    assert below["lower_passes"] is True
    assert below["verdict"] == "failed"


@pytest.mark.parametrize(
    "fault", ["game", "size", "number", "summary", "unreplayable", "missing", "extra", "duplicate"]
)
def test_invalid_simulation_log_preserves_h2(
    runner: run.Run,
    monkeypatch: pytest.MonkeyPatch,
    fault: str,
    reduced_intervals: None,
    stub_chance: None,
) -> None:
    groups = small_groups()
    monkeypatch.setattr(held_out, "read_groups", Mock(return_value=groups))
    monkeypatch.setattr(steps.Steps, "open_loop", observed_scores)
    monkeypatch.setattr(score, "SIMULATED_GROUPS", 4)
    monkeypatch.setattr(score, "HALF_ENSEMBLE", 2)

    table = registered.read_amounts()
    payload: dict[str, Any] = {"digests": {}, "simulations": {arm: [] for arm in BANDS}}
    directory = (runner.guard.directory / "closed-loop").relative_to(runner.guard.storage)
    damaged = (directory / "alone/2-FE/0.jsonl").as_posix()
    damaged_rounds: data.Rounds = ()

    def probability(view: kernel.View) -> Floats:
        return np.full(5, 0.2)

    for cell, game in GAMES.items():
        for number in range(4):
            for arm in BANDS:
                name = (directory / arm / cell / f"{number}.jsonl").as_posix()
                if name == damaged and fault == "missing":
                    continue
                output = kernel.play(
                    game,
                    [probability] * game.size,
                    table,
                    13,
                    f"registered|{cell}|{number}",
                    open_channel=arm != "alone",
                )
                if name == damaged and fault in ("game", "size", "number", "summary"):
                    game_cell = {"game": "2-EI", "size": "4-FE"}.get(fault, cell)
                    log_number = 1 if fault == "number" else number
                    other = GAMES[game_cell]
                    output = kernel.play(
                        other,
                        [probability] * other.size,
                        table,
                        23,
                        f"registered|{cell}|{log_number}",
                        open_channel=arm != "alone",
                    )
                    damaged_rounds = kernel.replay(output.bytes).rounds
                dest = runner.guard.storage / name
                dest.parent.mkdir(parents=True, exist_ok=True)
                raw = (
                    b"invalid log\n"
                    if name == damaged and fault == "unreplayable"
                    else output.bytes
                )
                dest.write_bytes(raw)
                payload["digests"][name] = guard.digest(raw)
                payload["simulations"][arm].append(name)
                if name == damaged and fault in ("extra", "duplicate"):
                    filename = "4.jsonl" if fault == "extra" else "00.jsonl"
                    extra = dest.with_name(filename)
                    extra.write_bytes(raw)
                    payload["digests"][extra.relative_to(runner.guard.storage).as_posix()] = (
                        guard.digest(raw)
                    )
    original_state = runner.guard.state

    def state(step: str) -> dict[str, Any] | None:
        original = original_state(step)
        if step == "closed-loop":
            assert original is not None
            return {**original, "payload": payload}
        return original

    monkeypatch.setattr(runner.guard, "state", state)
    summaries = compare.summaries

    def reject(rows: Sequence[Sequence[int]], game: Game) -> Floats:
        if rows == damaged_rounds:
            if fault == "summary":
                raise RuntimeError("invalid summary")
            pytest.fail("a log from a different slot reached the summary")
        return summaries(rows, game)

    monkeypatch.setattr(compare, "summaries", reject)

    result = runner.execute("held-out")
    assert result["status"] == "completed"
    assert result["payload"]["outcome"] == {"H2": "failed", "H3": "no verdict"}
    assert set(result["payload"]["h2"]) == {"alone", "prompted"}
    assert result["payload"]["h2"]["prompted"]["estimate"] == 0
    assert set(result["payload"]["h3"]) == {"prompted"}
    assert set(result["payload"]["coverage"]) == {"zoon", "prompted"}


@pytest.mark.parametrize(
    "stop",
    [clients.StopReason.WITHDRAWN, clients.StopReason.VERSION, clients.StopReason.CAP],
)
def test_held_out_early_decision_stop_keeps_saved_scores(
    runner: run.Run,
    monkeypatch: pytest.MonkeyPatch,
    stop: clients.StopReason,
    reduced_intervals: None,
    stub_chance: None,
) -> None:
    groups = small_groups()
    monkeypatch.setattr(held_out, "read_groups", Mock(return_value=groups))
    monkeypatch.setattr(
        simulation, "read_recalibration", Mock(return_value=prompted.Recalibration())
    )
    built = {
        cell: np.tile(compare.summaries(((0,) * game.size,) * 20, game), (100, 1))
        for cell, game in GAMES.items()
    }
    monkeypatch.setattr(held_out, "band_ensembles", Mock(return_value=dict.fromkeys(BANDS, built)))
    driver = runner.steps
    score_keys = {
        "h2",
        "h3",
        "summaries",
        "coverage",
        "game_left_out",
        "below_floor",
        "h2_rescored",
        "against_chance",
    }
    saved: dict[str, Any] = {}

    class Replies(clients.StubClient):
        def ask(self, request: clients.Request) -> clients.Response:
            if saved:
                pytest.fail("a request followed the terminal stop")
            state = runner.guard.state("held-out")
            assert state is not None and state["status"] == "running"
            assert score_keys <= state["payload"].keys()
            saved.update((key, state["payload"][key]) for key in score_keys)
            assert set(saved["h2"]) == {"alone"}
            assert set(saved["h3"]) == {"alone", "prompted"}
            if stop == clients.StopReason.WITHDRAWN:
                raise clients.TerminalStop(stop)
            reply = super().ask(request)
            if stop == clients.StopReason.VERSION:
                return replace(reply, version="different-version")
            return replace(reply, input_tokens=10**9)

    driver.client = Replies("decision")
    result = runner.execute("held-out")
    assert result["status"] == "terminal"
    assert result["reason"] == stop.value
    assert result["payload"]["outcome"] == {
        "H2": "no verdict",
        "H3": "no verdict",
        "reason": stop.name,
    }
    assert saved.keys() == score_keys
    assert {key: result["payload"][key] for key in score_keys} == saved
    with runner.guard.lock():
        runner.guard.before("report")


def test_steps_refuses_end_chat_for_held_out(tmp_path: Path) -> None:
    runner = run.Run(tmp_path, client=clients.StubClient("decision"))
    with pytest.raises(clients.GuardRefusal, match="accepted only for closed-loop or recall"):
        runner.steps.execute("held-out", end_chat="operator ended the arm")
    assert not runner.guard.directory.exists()


@pytest.mark.parametrize("fault", ["storage", "mismatch"])
def test_held_out_distinguishes_chat_storage_fault_from_replay_mismatch(
    runner: run.Run,
    monkeypatch: pytest.MonkeyPatch,
    reduced_intervals: None,
    stub_chance: None,
    fault: str,
) -> None:
    groups = small_groups()
    coded = small_decisions(groups)
    arms = {
        arm: {
            cell: np.random.default_rng(201 + index * 19 + game_index).uniform(
                0.07, 0.89, (score.SIMULATED_GROUPS, len(compare.SUMMARIES))
            )
            for game_index, cell in enumerate(GAMES)
        }
        for index, arm in enumerate((*BANDS, "chat"))
    }
    for ensembles in arms.values():
        for cell in score.UNDEFINED_GAMES:
            ensembles[cell][:, -1] = np.nan

    monkeypatch.setattr(held_out, "read_groups", Mock(return_value=groups))
    monkeypatch.setattr(
        held_out, "coded_scores", Mock(return_value={a: coded[a] for a in BANDS[:2]})
    )
    monkeypatch.setattr(held_out, "band_ensembles", Mock(return_value={a: arms[a] for a in BANDS}))
    monkeypatch.setattr(steps.Steps, "open_loop", Mock(return_value=coded["prompted"]))
    monkeypatch.setattr(
        runner.guard,
        "recall_chat_record",
        Mock(return_value={"status": "usable", "cause": None, "endings": [], "transcript": {}}),
    )

    if fault == "storage":
        failure = chat.StorageInterruption("chat transcript could not be read")
    else:
        failure = chat.Unusable(chat.Cause.REPLAY)
    monkeypatch.setattr(held_out, "chat_ensemble", Mock(side_effect=failure))

    if fault == "storage":
        with pytest.raises(chat.StorageInterruption, match="could not be read"):
            runner.execute("held-out")
        with runner.guard.lock():
            state = runner.guard.state("held-out")
        assert state is not None and state["status"] == "interrupted"
        assert state["payload"].get("chat_endings", []) == []
        assert state["payload"]["chat"]["status"] == "usable"
        assert state["payload"]["chat"]["cause"] is None
        monkeypatch.setattr(held_out, "chat_ensemble", Mock(return_value=arms["chat"]))

    result = runner.execute("held-out")
    assert result["status"] == "completed"
    payload = result["payload"]
    assert set(payload["h2"]) == {"alone", "prompted"}
    assert set(payload["h3"]) == {"alone", "prompted"}
    if fault == "storage":
        assert payload["chat_comparison"] is not None
        assert payload["chat"]["status"] == "usable"
        assert payload.get("chat_endings", []) == []
    else:
        assert payload["chat_comparison"] is None
        assert payload["chat"]["cause"] == "REPLAY"
        assert payload["chat_endings"] == [{"step": "held-out", "cause": "REPLAY"}]


@pytest.mark.parametrize(
    "slot",
    [
        "unknown/2-FE/101.jsonl",
        "zoon/2-AI/nested/102.jsonl",
        "103.jsonl",
        "zoon/prompted/4-MI/104.jsonl",
    ],
)
def test_unattributed_log_fault_invalidates_every_band_arm(
    slot: str,
    full_ensemble: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    reduced_intervals: None,
    stub_chance: None,
) -> None:
    root = shutil.copytree(full_ensemble, tmp_path / "repo")
    monkeypatch.setitem(sys.modules, "matio", synthetic_groups.FakeMatio)
    runner = run.Run(root, client=clients.StubClient("decision"))
    gate = runner.guard
    bad = gate.directory / "closed-loop" / slot
    bad.parent.mkdir(parents=True, exist_ok=True)
    raw = f"unregistered entry at {slot}\n".encode()
    bad.write_bytes(raw)
    bad_name = bad.relative_to(gate.storage).as_posix()
    state = gate.state

    def include_unexpected_slot(step: str) -> dict[str, Any] | None:
        saved = state(step)
        if step == "closed-loop":
            assert saved is not None
            payload = saved["payload"]
            saved["payload"] = {
                **payload,
                "digests": {**payload["digests"], bad_name: guard.digest(raw)},
            }
        return saved

    monkeypatch.setattr(gate, "state", include_unexpected_slot)
    expected: dict[str, held_out.Comparison] = {}

    def coded(_gate: guard.Guard, groups: Sequence[data.Group]) -> dict[str, score.Decisions]:
        assert len(groups) == 143
        assert {g.cell for g in groups} == set(GAMES)
        table = small_decisions(groups)
        for arm in ("alone", "prompted"):
            expected[arm] = held_out.comparison(
                held_out.h2_difference(groups, table["zoon"], table[arm]), score.H2_THRESHOLD
            )
        return {a: table[a] for a in ("zoon", "alone")}

    def open_loop(
        _steps: steps.Steps, groups: Sequence[data.Group], _decisions: score.Decisions
    ) -> score.Decisions:
        return small_decisions(groups)["prompted"]

    monkeypatch.setattr(held_out, "coded_scores", coded)
    monkeypatch.setattr(steps.Steps, "open_loop", open_loop)
    monkeypatch.setattr(held_out, "game_left_out", Mock(return_value={}))

    result = runner.execute("held-out")
    assert result["status"] == "completed"
    payload = result["payload"]
    assert payload["h2"] == expected
    assert expected["alone"]["estimate"] != expected["prompted"]["estimate"]
    assert payload["outcome"]["H2"] == score.hypothesis_verdict(
        expected["alone"]["verdict"], expected["prompted"]["verdict"]
    )
    assert payload["outcome"]["H3"] == "no verdict"
    assert payload["h3"] == {}
    assert payload["coverage"] == {}
