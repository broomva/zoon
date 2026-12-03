import io
import json
import subprocess
import urllib.error
import urllib.request
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from html import escape
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from zoon import audience
from zoon.audience import model as transport
from zoon.audience.__main__ import main
from zoon.audience.study import parse_ratings, parse_themes
from zoon.lab import mcp as tools

LIKED = [0.0, 0.0, 0.1, 0.3, 0.6]
DISLIKED = [0.5, 0.3, 0.2, 0.0, 0.0]


@dataclass
class Fake:
    """Likes the text that says 'free', dislikes the rest, and rates by the words used."""

    name: str = "fake"
    calls: list[tuple[str, str]] = field(default_factory=list[tuple[str, str]])
    bad_ratings: int = 0

    def __call__(self, system: str, prompt: str) -> str:
        self.calls.append((system, prompt))
        if system.startswith("You score"):
            if self.bad_ratings:
                self.bad_ratings -= 1
                return "[[0.5, 0.5]]"
            rows = [LIKED if "glad" in line else DISLIKED for line in prompt.splitlines()]
            return "Here you go: " + json.dumps(rows)
        if system.startswith("You read"):
            return '{"for": ["it is free"], "against": ["it costs money"], "notable": []}'
        return "I am glad to have it." if "free" in prompt else "It is not for me."


@dataclass
class FakeScorer:
    """Rates one answer at a time by the words used."""

    name: str = "scorer"
    calls: list[tuple[str, str, tuple[str, ...]]] = field(
        default_factory=list[tuple[str, str, tuple[str, ...]]]
    )
    bad: int = 0

    def score(self, text: str, question: str, levels: Sequence[str]) -> list[float]:
        self.calls.append((text, question, tuple(levels)))
        if self.bad:
            self.bad -= 1
            return [0.5, 0.2, 0.0, 0.0, 0.0]
        return LIKED if "glad" in text else DISLIKED


SCENARIO = audience.Scenario(
    name="Offer <b>",
    variants={"Paid": "It costs ten dollars.", "Free": "It is free. <script>x</script>"},
    audience=(
        audience.Segment("Owners", "Owns a shop", 0.4),
        audience.Segment("Staff", "Works in a shop", 0.35, (18, 30)),
        audience.Segment("Students", "Studies", 0.25, (18, 22)),
    ),
    scale="purchase",
    people=20,
    seed=3,
)


def test_panel_follows_shares_and_the_seed() -> None:
    people = SCENARIO.panel()
    assert SCENARIO.counts() == (8, 7, 5)
    assert [p.number for p in people] == list(range(1, 21))
    assert [sum(p.segment == name for p in people) for name in ("Owners", "Staff", "Students")] == [
        8,
        7,
        5,
    ]
    assert people == SCENARIO.panel()
    assert people != replace(SCENARIO, seed=4).panel()
    assert all("With money" in p.description for p in people)
    assert all("With money" not in p.description for p in replace(SCENARIO, scale="try").panel())
    ages = [int(p.description.split("Age ")[1].split(".")[0]) for p in people[15:]]
    assert all(18 <= age <= 22 for age in ages)
    extra = replace(SCENARIO, traits={"Lives in": ("a city", "a village")}).panel()
    assert {p.description.split("Lives in: ")[1] for p in extra} == {"a city.", "a village."}


def test_uneven_shares_still_fill_the_panel() -> None:
    thirds = replace(
        SCENARIO,
        audience=tuple(audience.Segment(n, "Someone") for n in ("a", "b", "c")),
        people=20,
    )
    assert thirds.counts() == (7, 7, 6)


@pytest.mark.parametrize(
    "change",
    [
        {"scale": "loyalty"},
        {"variants": {}},
        {"variants": {"a": " "}},
        {"people": 3},
        {"audience": []},
        {"scale": ["a", "b", "c", "d"]},
        {"scale": ["a", "b", "c", "d", "e"]},
        {"colour": "red"},
        {"audience": [{"name": "x"}]},
        {"audience": [{"name": "x", "who": "y", "share": 0}]},
    ],
)
def test_bad_scenarios_are_refused(change: dict[str, Any]) -> None:
    raw = {**audience.EXAMPLE.to_dict(), "question": "", **change}
    with pytest.raises(ValueError):
        audience.Scenario.from_dict(raw)


def test_scenario_round_trips_and_custom_scales_work() -> None:
    assert audience.Scenario.from_json(json.dumps(audience.EXAMPLE.to_dict())) == audience.EXAMPLE
    labels = ["never", "rarely", "sometimes", "often", "always"]
    custom = audience.Scenario.from_dict(
        {**audience.EXAMPLE.to_dict(), "scale": labels, "question": "How often?"}
    )
    assert list(custom.labels) == labels and custom.asked == "How often?"
    assert replace(SCENARIO, question="").asked == audience.SCALES["purchase"][0]


def test_run_rates_the_better_variant_higher() -> None:
    fake = Fake()
    study = audience.run(SCENARIO, fake)
    summary = study.summary(resamples=200)
    assert study.ratings.shape == (20, 2, 5)
    assert np.allclose(study.ratings.sum(axis=2), 1)
    paid, free = summary["variants"]["Paid"], summary["variants"]["Free"]
    assert paid["mean"] == pytest.approx(1.7) and free["mean"] == pytest.approx(4.5)
    assert paid["low"] <= paid["mean"] <= paid["high"]
    assert free["favourable"] == pytest.approx(0.9) and free["unfavourable"] == 0
    assert paid["shares"] == DISLIKED and sum(free["shares"]) == pytest.approx(1)
    difference = summary["differences"]["Free"]
    assert difference["against"] == "Paid" and difference["difference"] == pytest.approx(2.8)
    assert difference["low"] > 0
    assert summary["segments"]["Staff"] == {"people": 7, "means": {"Paid": 1.7, "Free": 4.5}}
    assert summary["themes"]["Free"]["for"] == ["it is free"]
    assert summary["quotes"]["Paid"][0]["answer"] == "It is not for me."
    assert len(study.records()) == 40
    json.dumps(summary, allow_nan=False)


def test_each_person_answers_alone_and_the_rater_is_blind() -> None:
    fake = Fake()
    audience.run(SCENARIO, fake, themes=False)
    people = [call for call in fake.calls if call[0].startswith("You are taking part")]
    raters = [call for call in fake.calls if call[0].startswith("You score")]
    assert len(people) == 40 and len(raters) == 4 and len(fake.calls) == 44
    assert all(prompt.endswith("How likely are you to buy this?") for _, prompt in people)
    assert all("glad" not in prompt and "not for me" not in prompt for _, prompt in people)
    for system, prompt in raters:
        assert "Paid" not in system + prompt and "ten dollars" not in system + prompt
        assert "5 = definitely would buy it" in system
        kinds = {"glad" in line for line in prompt.splitlines()}
        assert kinds == {True, False}, "each batch mixes answers from both variants"


def test_unusable_ratings_are_asked_again_and_then_give_up() -> None:
    fake = Fake(bad_ratings=2)
    study = audience.run(SCENARIO, fake, themes=False, workers=1)
    assert len([c for c in fake.calls if c[0].startswith("You score")]) == 6
    assert study.summary(resamples=10)["variants"]["Free"]["mean"] == pytest.approx(4.5)
    with pytest.raises(RuntimeError, match="No usable answer for rate"):
        audience.run(SCENARIO, Fake(bad_ratings=50), themes=False, workers=1)


@pytest.mark.parametrize(
    "reply",
    [
        "no table",
        "[[0.2, 0.2, 0.2, 0.2, 0.2]]",
        "[[1, 0, 0, 0, 0], [0, 0, 0, 0, 0.5]]",
        "[[1.2, -0.2, 0, 0, 0], [0, 0, 0, 0, 1]]",
        '[[1, 0, 0, 0, 0], ["a", 0, 0, 0, 1]]',
        "[[1, 0, 0, 0], [0, 0, 0, 1]]",
    ],
)
def test_ratings_must_be_a_full_table_of_probabilities(reply: str) -> None:
    with pytest.raises(ValueError):
        parse_ratings(reply, 2)


def test_ratings_and_themes_are_read_from_a_wordy_reply() -> None:
    rows = parse_ratings("Sure.\n[[0.5, 0.5, 0, 0, 0], [0, 0, 0, 0.49, 0.49]]\nDone.", 2)
    assert rows[1].tolist() == [0, 0, 0, 0.5, 0.5]
    assert parse_themes('```json\n{"for": ["a"], "against": []}\n```') == {
        "for": ["a"],
        "against": [],
        "notable": [],
    }
    with pytest.raises(ValueError):
        parse_themes('{"for": "a"}')


def test_a_stored_run_asks_nothing_twice(tmp_path: Path) -> None:
    path = tmp_path / "run" / "answers.jsonl"
    first = audience.run(SCENARIO, Fake(), store=audience.Store(path))
    silent = Fake()
    second = audience.run(SCENARIO, silent, store=audience.Store(path))
    assert silent.calls == []
    assert second.answers == first.answers and np.array_equal(second.ratings, first.ratings)
    assert len(path.read_text().splitlines()) == 40 + 4 + 2
    other = Fake(name="other")
    audience.run(SCENARIO, other, store=audience.Store(path))
    assert len(other.calls) == 46, "another model does not reuse the stored answers"


def test_the_claude_command_runs_bare_and_reads_the_reply(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, Any] = {}
    reply = {"result": " Fine. ", "is_error": False}

    def run(command: list[str], **options: Any) -> subprocess.CompletedProcess[str]:
        seen.update(command=command, **options)
        return subprocess.CompletedProcess(command, 0, json.dumps(reply), "")

    def found(_: str) -> str | None:
        return "/bin/claude"

    def missing(_: str) -> str | None:
        return None

    def refused(command: list[str], **_: Any) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(command, 1, "", "not signed in")

    monkeypatch.setattr(transport.shutil, "which", found)
    monkeypatch.setattr(transport.subprocess, "run", run)
    assert audience.ClaudeCLI("small")("Be a person.", "What now?") == "Fine."
    command = seen["command"]
    assert command[:3] == ["/bin/claude", "--print", "--model"] and command[3] == "small"
    assert command[command.index("--system-prompt") + 1] == "Be a person."
    assert command[command.index("--tools") + 1] == ""
    assert command[command.index("--setting-sources") + 1] == ""
    assert {"--strict-mcp-config", "--no-session-persistence"} <= set(command)
    assert seen["input"] == "What now?" and Path(seen["cwd"]).is_dir()
    assert Path(seen["cwd"]) != Path.cwd() and not any(Path(seen["cwd"]).iterdir())

    reply["is_error"] = True
    with pytest.raises(RuntimeError, match="failed"):
        audience.ClaudeCLI()("s", "p")
    monkeypatch.setattr(transport.subprocess, "run", refused)
    with pytest.raises(RuntimeError, match="not signed in"):
        audience.ClaudeCLI()("s", "p")
    monkeypatch.setattr(transport.shutil, "which", missing)
    with pytest.raises(RuntimeError, match="claude command was not found"):
        audience.ClaudeCLI()("s", "p")


def test_command_line_writes_the_result_and_an_escaped_report(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    main(["example"])
    assert audience.Scenario.from_json(capsys.readouterr().out) == audience.EXAMPLE

    file = tmp_path / "offer.json"
    file.write_text(json.dumps(SCENARIO.to_dict()))
    main(["run", str(file), "--people", "8"], model=Fake())
    output = capsys.readouterr().out
    assert "Asked of 8 simulated people" in output and "Free minus Paid: +2.80" in output
    assert output.rstrip().endswith(audience.LIMITS)
    result = json.loads((tmp_path / "offer" / "result.json").read_text())
    assert result["summary"]["people"] == 8 and len(result["records"]) == 16
    page = (tmp_path / "offer" / "report.html").read_text()
    assert "<script>" not in page and "&lt;script&gt;" in page and "Offer &lt;b&gt;" in page
    assert escape(audience.LIMITS) in page and page.count("<svg") == 2

    main(
        ["run", str(file), "--out", str(tmp_path / "again"), "--json", "--no-themes"], model=Fake()
    )
    assert json.loads(capsys.readouterr().out)["themes"] == {}
    file.write_text("{")
    with pytest.raises(SystemExit, match="not valid JSON"):
        main(["run", str(file)], model=Fake())


def test_tool_functions(monkeypatch: pytest.MonkeyPatch) -> None:
    example = tools.react_example()
    assert audience.Scenario.from_dict(example["scenario"]) == audience.EXAMPLE
    assert example["scales"] == ["purchase", "share", "support", "try"]

    def fake(name: str) -> Fake:
        return Fake(name)

    monkeypatch.setattr(audience, "ClaudeCLI", fake)
    answer = tools.react(SCENARIO.to_dict(), model="tiny")
    assert answer["result"]["model"] == "tiny" and answer["text"].endswith(audience.LIMITS)
    json.dumps(answer, allow_nan=False)


def test_a_scorer_rates_each_answer_alone_and_blind(tmp_path: Path) -> None:
    fake, scorer = Fake(), FakeScorer()
    path = tmp_path / "answers.jsonl"
    study = audience.run(SCENARIO, fake, rater=scorer, themes=False, store=audience.Store(path))
    assert len(fake.calls) == 40 and all(s.startswith("You are taking part") for s, _ in fake.calls)
    assert len(scorer.calls) == 40 and study.model == "fake, rated by scorer"
    for text, question, levels in scorer.calls:
        assert "How likely are you to buy this?" in text and text.count("One person answered") == 1
        assert ("glad" in text) != ("not for me" in text), "one answer in each request"
        assert "Paid" not in text + question and "ten dollars" not in text + question
        assert levels == SCENARIO.labels and question == "".join(question.splitlines())
    assert {"glad" in text for text, _, _ in scorer.calls[:6]} == {True, False}, "mixed order"
    summary = study.summary(resamples=10)
    assert summary["variants"]["Paid"]["mean"] == pytest.approx(1.7)
    assert summary["variants"]["Free"]["mean"] == pytest.approx(4.5)
    assert summary["model"] == "fake, rated by scorer"

    silent_model, silent_scorer = Fake(), FakeScorer()
    again = audience.run(
        SCENARIO, silent_model, rater=silent_scorer, themes=False, store=audience.Store(path)
    )
    assert silent_model.calls == [] and silent_scorer.calls == []
    assert np.array_equal(again.ratings, study.ratings)
    batch = Fake()
    audience.run(SCENARIO, batch, themes=False, store=audience.Store(path))
    assert len(batch.calls) == 4, "the model rates again; a scorer's stored ratings are not its own"
    relabelled = replace(
        SCENARIO, scale=("no", "unlikely", "maybe", "likely", "yes"), question=SCENARIO.asked
    )
    other = FakeScorer()
    audience.run(relabelled, Fake(), rater=other, themes=False, store=audience.Store(path))
    assert len(other.calls) == 40, "other scale labels are rated afresh"


def test_unusable_scores_are_asked_again_and_then_give_up() -> None:
    scorer = FakeScorer(bad=2)
    study = audience.run(SCENARIO, Fake(), rater=scorer, themes=False, workers=1)
    assert len(scorer.calls) == 42 and np.allclose(study.ratings.sum(axis=2), 1)
    with pytest.raises(RuntimeError, match="No usable answer for rate 0"):
        audience.run(SCENARIO, Fake(), rater=FakeScorer(bad=50), themes=False, workers=1)


def test_the_decisions_request_and_reply(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[urllib.request.Request] = []
    slept: list[float] = []
    reply: dict[str, Any] = {
        "answers": {
            "rating": {
                "type": "score",
                "score": 1.2,
                "probabilities": {"2": 0.2, "0": 0.1, "1": 0.7, "4": 0.0, "3": 0.0},
            }
        }
    }

    def opened(request: urllib.request.Request, timeout: float) -> io.BytesIO:
        seen.append(request)
        assert timeout == 60.0
        return io.BytesIO(json.dumps(reply).encode())

    def refused(request: urllib.request.Request, timeout: float) -> io.BytesIO:
        raise urllib.error.HTTPError(request.full_url, status, "no", {}, io.BytesIO(b"slow down"))  # type: ignore[arg-type]

    def unreachable(request: urllib.request.Request, timeout: float) -> io.BytesIO:
        raise urllib.error.URLError("no route")

    monkeypatch.setattr(transport.urllib.request, "urlopen", opened)
    monkeypatch.setattr(transport.time, "sleep", slept.append)
    monkeypatch.delenv(transport.KEY_VARIABLE, raising=False)
    decisions = audience.GeminiDecisions()
    with pytest.raises(RuntimeError, match="Set GEMINI_API_KEY"):
        decisions.score("text", "which?", ["a", "b", "c", "d", "e"])
    assert seen == []

    monkeypatch.setenv(transport.KEY_VARIABLE, " not-a-real-key ")
    assert decisions.score("An answer.", "Which?", ["a", "b", "c", "d", "e"]) == [
        0.1,
        0.7,
        0.2,
        0.0,
        0.0,
    ]
    (request,) = seen
    assert request.full_url == "https://generativelanguage.googleapis.com/v1beta/decisions"
    assert (
        request.get_method() == "POST" and request.get_header("X-goog-api-key") == "not-a-real-key"
    )
    assert json.loads(request.data or b"") == {  # type: ignore[arg-type]
        "model": "gemini-decision-1",
        "input": "An answer.",
        "questions": {
            "rating": {
                "type": "score",
                "instructions": "Which?",
                "criteria": ["a", "b", "c", "d", "e"],
            }
        },
    }

    del reply["answers"]["rating"]["probabilities"]["3"]
    with pytest.raises(RuntimeError, match="lacks a probability"):
        decisions.score("t", "q", ["a", "b", "c", "d", "e"])

    monkeypatch.setattr(transport.urllib.request, "urlopen", refused)
    for status, pauses in ((429, [2.0]), (503, [2.0, 2.0]), (400, [2.0, 2.0])):
        with pytest.raises(RuntimeError, match=rf"\({status}\): slow down") as failure:
            decisions.score("t", "q", ["a", "b", "c", "d", "e"])
        assert slept == pauses and "not-a-real-key" not in str(failure.value)
    monkeypatch.setattr(transport.urllib.request, "urlopen", unreachable)
    with pytest.raises(RuntimeError, match="no route"):
        decisions.score("t", "q", ["a", "b", "c", "d", "e"])


def test_the_rater_option_needs_its_key_before_anything_is_asked(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(transport.KEY_VARIABLE, raising=False)
    file = tmp_path / "offer.json"
    file.write_text(json.dumps(SCENARIO.to_dict()))
    fake = Fake()
    with pytest.raises(SystemExit, match="Set GEMINI_API_KEY"):
        main(["run", str(file), "--rater", "gemini-decision-1"], model=fake)
    assert fake.calls == []
    with pytest.raises(RuntimeError, match="Set GEMINI_API_KEY"):
        tools.react(SCENARIO.to_dict(), rater="gemini-decision-1")

    main(["run", str(file), "--no-themes"], model=Fake(), rater=FakeScorer())
    assert "Model: fake, rated by scorer." in capsys.readouterr().out
    assert "rated by scorer" in (tmp_path / "offer" / "report.html").read_text()
