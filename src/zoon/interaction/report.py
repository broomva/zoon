"""Render the interaction result from guarded records."""

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any, cast

import numpy as np

from zoon.interaction import chat, decisions, kernel, measure, person, prompted, score, simulation
from zoon.interaction.games import GAMES
from zoon.interaction.guard import RESULT_PATH as RESULT_PATH
from zoon.interaction.measure import Floats
from zoon.pilot import clients, prices


def verdicts(
    states: Sequence[dict[str, Any]], replay: Mapping[str, str] | None = None
) -> dict[str, str]:
    for state in states:
        if state["status"] == "terminal":
            outcome = {**state["payload"]["outcome"], "reason": state["reason"]}
            break
    else:
        held = payload_for(states, "held-out")
        outcome = dict(held.get("outcome", {"H2": "no verdict", "H3": "no verdict"}))
    failures = sorted(check for check, status in (replay or {}).items() if status == "failed")
    if failures:
        outcome.update({"H3": "no verdict", "H3 replay": ", ".join(failures)})
    return outcome


def render_verdicts(outcome: Mapping[str, str]) -> list[str]:
    lines = ["## Verdicts", "", f"- H2: {outcome['H2']}", f"- H3: {outcome['H3']}"]
    if "H3 replay" in outcome:
        lines.append(f"- H3 replay: {outcome['H3 replay']}")
    if "reason" in outcome:
        lines.append(f"- Run ended: {public_text(outcome['reason'])}")
    return lines


def prompted_matches(
    game: kernel.Run,
    recalibration: prompted.Recalibration,
    entries: Mapping[str, clients.Entry],
) -> bool:
    """Check each kernel intent against the exact request sent in its simulated history."""
    header = json.loads(game.log[0])
    rules = GAMES[header["cell"]]
    opened = header["open"]
    histories: list[list[kernel.Observation]] = [[] for _ in range(rules.size)]
    records = iter(intents(game))
    matches = True
    for points in game.rounds:
        contributions = tuple(enumerate(points))
        payoffs = kernel.balance(rules, points) if opened else None
        for seat, history in enumerate(histories):
            intent = next(records)
            view = kernel.View(rules, seat, tuple(history), opened)
            key = decisions.request_key(simulation.decision_request(view))
            entry = entries.get(key)
            if entry is None:
                matches = False
            else:
                used = np.array(
                    [entry.response.probabilities[answer] for answer in prompted.ANSWERS]
                )
                expected = recalibration.apply(used)
                if not np.allclose(intent["returned"], expected, rtol=0, atol=1e-12):
                    matches = False
            visible = contributions if opened else ((seat, points[seat]),)
            history.append(kernel.Observation(visible, payoffs))
    return matches


def intents(run: kernel.Run) -> list[dict[str, Any]]:
    return [row for line in run.log if (row := json.loads(line))["kind"] == "intent"]


def null_checks(law: person.Person, amounts: kernel.Amounts) -> dict[str, bool]:
    numbers = law.numbers.copy()
    others = 2 * law.candidate.phase_size + law.candidate.features.index("others")
    numbers[others] = 0
    zero_weight = replace(law, numbers=numbers)
    equal_choices = True
    equal_probabilities = True
    for cell, game in sorted(GAMES.items()):
        for n in range(score.SIMULATED_GROUPS):
            group = f"{score.SIMULATION_PREFIX}|{cell}|{n}"
            choices = [
                [
                    (row["band"], row["points"])
                    for row in intents(
                        kernel.play(
                            game,
                            [kernel.Coded(zero_weight) for _ in range(game.size)],
                            amounts,
                            score.SEED,
                            group,
                            open_channel=opened,
                        )
                    )
                ]
                for opened in (True, False)
            ]
            equal_choices &= choices[0] == choices[1]

        def zero(view: kernel.View) -> Floats:
            return np.array([1.0, 0, 0, 0, 0])

        def full(view: kernel.View) -> Floats:
            return np.array([0, 0, 0, 0, 1.0])

        for seat in range(game.size):
            probabilities = [
                [
                    row["returned"]
                    for row in intents(
                        kernel.play(
                            game,
                            [kernel.Coded(law) if s == seat else other for s in range(game.size)],
                            amounts,
                            score.SEED,
                            f"{score.SIMULATION_PREFIX}|{cell}|0",
                            open_channel=False,
                        )
                    )
                    if row["seat"] == seat
                ]
                for other in (zero, full)
            ]
            equal_probabilities &= probabilities[0] == probabilities[1]
    return {
        "Zero others' weight preserves bands and points": equal_choices,
        "Replacing peers' play preserves closed-channel probabilities": equal_probabilities,
    }


COMPARISON_FIELDS = (
    "estimate",
    "lower",
    "upper",
    "threshold",
    "estimate_passes",
    "lower_passes",
    "verdict",
)
INTERVAL_COLUMNS = ("Estimate", "Lower", "Upper")
ABSOLUTE_PATH = re.compile(r"""(?<![\w:/])(?:[A-Za-z]:[\\/]|/(?!/))[^\s`"'<>|]+""")


def public_text(text: str) -> str:
    return ABSOLUTE_PATH.sub("[path omitted]", text)


def cell(value: object) -> str:
    if isinstance(value, bool):
        return "yes" if value else "no"
    if value is None:
        return "—"
    return public_text(str(value)).replace("|", r"\|").replace("\n", "<br>")


def table(
    title: str, columns: Sequence[str], rows: Sequence[Sequence[object]], note: str = ""
) -> list[str]:
    if not rows:
        return []
    return [
        "",
        f"## {title}",
        "",
        *([note, ""] if note else []),
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
        *("| " + " | ".join(map(cell, row)) + " |" for row in rows),
    ]


def payload_for(states: Sequence[dict[str, Any]], step: str) -> dict[str, Any]:
    for state in states:
        if state["step"] == step:
            return state["payload"]
    return {}


def scores(held: Mapping[str, Any], outcome: Mapping[str, str], chat_usable: bool) -> list[str]:
    primary = [
        (
            hypothesis,
            arm,
            *(
                "no verdict"
                if key == "verdict" and outcome[hypothesis] == "no verdict"
                else row[key]
                for key in COMPARISON_FIELDS
            ),
        )
        for hypothesis in ("H2", "H3")
        for arm, row in sorted(held.get(hypothesis.lower(), {}).items())
    ]
    note = (
        "Rows marked no verdict retain numbers computed before the run ended or a replay "
        "check failed. Those numbers decide nothing."
    )
    comparisons = (
        "Hypothesis",
        "Comparator",
        *INTERVAL_COLUMNS,
        "Threshold",
        "Estimate meets threshold",
        "Lower > 0",
        "Comparison verdict",
    )
    lines = table(
        "Gating comparisons",
        comparisons,
        primary,
        note if any(row[-1] == "no verdict" for row in primary) else "",
    )
    twins = [row for row in primary if row[1] == "alone"]
    lines.extend(
        table(
            "Own twin (same comparisons with alone)",
            comparisons,
            twins,
            note if any(row[-1] == "no verdict" for row in twins) else "",
        )
    )
    lines.extend(
        table(
            "H2 probabilities below the scoring floor",
            ("Arm", "Decisions"),
            sorted(held.get("below_floor", {}).items()),
        )
    )
    lines.extend(
        table(
            "H2 rescored with the coded-arm floor",
            ("Comparator", *INTERVAL_COLUMNS),
            [(arm, *row) for arm, row in sorted(held.get("h2_rescored", {}).items())],
        )
    )
    lines.extend(
        table(
            "H3 summary differences",
            ("Comparator", "Summary", *INTERVAL_COLUMNS),
            [
                (arm, summary, *row)
                for arm, values in sorted(held.get("summaries", {}).items())
                if arm != "chat" or chat_usable
                for summary, row in sorted(values.items())
            ],
            "For each game and replicate, draw n_g - 1 held-out groups with replacement "
            "and 50 of the 100 simulated group numbers without replacement, using the "
            "same draws for every arm. Apply the fixed per-summary game weights and take "
            "the 2.5th and 97.5th percentiles of the differences.",
        )
    )
    lines.extend(
        table(
            "H3 coverage",
            ("Arm", "Summary", "Share"),
            [
                (arm, summary, value)
                for arm, values in sorted(held.get("coverage", {}).items())
                if arm != "chat" or chat_usable
                for summary, value in sorted(values.items())
            ],
        )
    )
    lines.extend(
        table(
            "Game left out",
            ("Game", "Zoon mean", "Alone mean", "Difference", "Committed difference"),
            [
                (game, row["zoon"], row["alone"], row["difference"], row["committed_difference"])
                for game, row in sorted(held.get("game_left_out", {}).items())
            ],
        )
    )
    if chance := held.get("against_chance"):
        columns = ["Sample", *(label for label, _ in measure.BLOCKS[: len(chance["real"])])]
        rows: list[tuple[object, ...]] = [("Observed", *chance["real"])]
        rows.extend((index, *row) for index, row in enumerate(chance["chance"], 1))
        lines.extend(table("When closeness arises", columns, rows))
    return lines


def calibration(payload: Mapping[str, Any], fitted: Mapping[str, int]) -> list[str]:
    numbers = payload.get("recalibration", [])
    lines = table(
        "Fitted-number counts",
        ("Arm", "Count"),
        sorted({**fitted, "prompted": len(numbers), "chat": 0}.items()),
    )
    lines.extend(
        table(
            "Recalibration",
            ("Number", "Value"),
            list(zip(("Beta", "Shift 1", "Shift 2", "Shift 3", "Shift 4"), numbers, strict=False)),
        )
    )
    lines.extend(
        table(
            "Disguise",
            ("Measure", "Value"),
            sorted(payload.get("disguise", {}).items()),
        )
    )
    return lines


def recognition(states: Sequence[dict[str, Any]]) -> list[str]:
    latest: dict[str, Any] = next(
        (state["payload"] for state in reversed(states) if "recall" in state["payload"]),
        dict[str, Any](),
    )
    replies = {row["game"]: row for row in cast(list[dict[str, Any]], latest.get("recall", []))}
    lines = ["", "## Recognition check", ""]
    if "stopped_by" in latest:
        lines.append(f"Recall stopped by: {latest['stopped_by'] or 'none'}")
        lines.append("")
    for game in sorted(GAMES):
        row = replies.get(game, {})
        response = row.get("response")
        flagged = row.get("flagged", False)
        lines.extend(
            [
                f"### {game}",
                "",
                f"- Status: {row.get('status', 'not asked')}",
                f"- Flagged: {'yes' if flagged else 'no'}",
            ]
        )
        if response is not None:
            lines.extend(
                [
                    f"- Version: {public_text(response['version'])}",
                    f"- Input tokens: {response['input_tokens']}",
                    f"- Output tokens: {response['output_tokens']}",
                    f"- Thinking tokens: {response['thinking_tokens']}",
                    f"- Transcript line: {row['line']}",
                    f"- Entry digest: {row['entry_digest']}",
                ]
            )
        reply = public_text(response["text"]) if response else ""
        if reply:
            fence = "`" * max(3, 1 + max((len(x) for x in re.findall(r"`+", reply)), default=0))
            lines.extend(["", fence, reply, fence, ""])
        else:
            lines.extend(["", "no reply", ""])
    return lines


def chat_status(states: Sequence[dict[str, Any]]) -> dict[str, str | None]:
    if not any(state["step"] == "recall" and state["status"] == "completed" for state in states):
        return {"status": "not run", "cause": None}
    recall = payload_for(states, "recall").get("chat", {})
    held = payload_for(states, "held-out").get("chat", {})
    cause = recall.get("cause") or held.get("cause")
    if cause:
        return {"status": "unusable", "cause": cause}
    return {"status": recall.get("status", "not run"), "cause": None}


def chat_section(states: Sequence[dict[str, Any]], final: Mapping[str, str | None]) -> list[str]:
    held = payload_for(states, "held-out")
    records = [
        (state["step"], state["payload"]["chat"])
        for state in states
        if "status" in state["payload"].get("chat", {})
    ]
    lines = ["", "## Chat arm", "", f"- Status: {final['status']}"]
    if final["cause"]:
        lines.append(f"- Cause: {final['cause']}")
    lines.extend(
        table(
            "Saved chat records",
            ("Step", "Status", "Cause", "Answered decisions", "Endings"),
            [
                (
                    step,
                    row["status"],
                    row["cause"],
                    row["answered_decisions"],
                    json.dumps(row["endings"], ensure_ascii=False, sort_keys=True),
                )
                for step, row in records
            ],
        )
    )
    if final["status"] == "usable" and (comparison := held.get("chat_comparison")) is not None:
        recall = payload_for(states, "recall").get("recall", [])
        label = "possibly recalled" if any(row["flagged"] for row in recall) else None
        lines.extend(
            table(
                "Chat comparison",
                ("Comparator", *INTERVAL_COLUMNS, "Recognition"),
                [("chat", *comparison, label)],
            )
        )
    return lines


def receipts(states: Sequence[dict[str, Any]]) -> list[str]:
    usage: list[tuple[object, ...]] = []
    transcripts: list[tuple[object, ...]] = []
    logs: list[tuple[object, ...]] = []
    for state in states:
        step, payload = state["step"], state["payload"]
        record = payload.get("chat", {})
        for model, totals in ((prices.DECISION.model, payload), (chat.MODEL, record)):
            if "calls" in totals:
                usage.append(
                    (
                        step,
                        model,
                        totals["calls"],
                        totals["input_tokens"],
                        totals["output_tokens"],
                        totals.get("thinking_tokens"),
                        totals["spending"],
                    )
                )
        for family, receipt in sorted(state["transcripts"].items()):
            transcripts.append((step, family + " checkpoint", receipt["digest"], None))
        for key in ("transcript", "answers", "disguise_answers"):
            if key in payload:
                transcripts.append((step, "decision " + key, payload[key]["digest"], None))
        if "fit_requests" in payload:
            transcripts.append((step, "decision fit requests", payload["fit_requests"], None))
        if "transcript" in record:
            receipt = record["transcript"]
            transcripts.append((step, "chat transcript", receipt["digest"], receipt["lines"]))
        logs.extend(
            (step, name, value)
            for name, value in sorted(
                (payload.get("digests", {}) | payload.get("chat_logs", {})).items()
            )
        )
    return [
        *table(
            "Recorded model usage",
            (
                "Step",
                "Model",
                "Calls",
                "Input tokens",
                "Output tokens",
                "Thinking tokens",
                "USD",
            ),
            usage,
        ),
        *table("Transcript digests", ("Step", "Record", "SHA-256", "Lines"), transcripts),
        *table("Game log digests", ("Step", "Log", "SHA-256"), logs),
    ]


@dataclass(frozen=True)
class Record:
    registered: str
    differences: Mapping[str, str]
    repairs: Sequence[dict[str, Any]]

    def lines(self, states: Sequence[dict[str, Any]]) -> list[str]:
        commits = [("Registration", self.registered)]
        commits.extend((state["step"], state["commit"]) for state in states)
        return [
            *table("Commits", ("Step", "Commit"), commits),
            *table(
                "Repairs",
                ("Number", "Commit", "Reason", "Changed files", "Digest"),
                [
                    (r["number"], r["commit"], r["reason"], ", ".join(r["files"]), r["digest"])
                    for r in self.repairs
                ],
            ),
            *table(
                "Files differing from registration",
                ("File", "Snapshot"),
                sorted(self.differences.items()),
            ),
        ]


def render(
    outcome: Mapping[str, str],
    replay: Mapping[str, str],
    null: Mapping[str, bool],
    states: Sequence[dict[str, Any]],
    fitted: Mapping[str, int],
    record: Record,
    final_chat: Mapping[str, str | None],
) -> bytes:
    lines = ["# Interaction test result", "", *render_verdicts(outcome)]
    lines.extend(scores(payload_for(states, "held-out"), outcome, final_chat["status"] == "usable"))
    lines.extend(["", "Supervision of the arms is unequal."])
    lines.extend(calibration(payload_for(states, "calibrate"), fitted))
    lines.extend(["", "## Null-interaction checks", ""])
    lines.extend(
        f"- {check}: {'passed' if passed else 'failed'}" for check, passed in sorted(null.items())
    )
    if replay:
        lines.extend(["", "## Replay", ""])
        lines.extend(f"- {check}: {status}" for check, status in sorted(replay.items()))
    lines.extend(chat_section(states, final_chat))
    lines.extend(recognition(states))
    lines.extend(receipts(states))
    lines.extend(record.lines(states))
    return ("\n".join(lines) + "\n").encode()
