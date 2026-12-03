"""Numeric bindings for the interaction pre-registration."""

import ast
import hashlib
import inspect
import re
from collections.abc import Callable, Iterable
from decimal import Decimal
from pathlib import Path
from textwrap import dedent
from typing import NamedTuple

import pytest

from tests.test_interaction_training import require_training
from zoon.interaction import (
    budget,
    chat,
    chat_prices,
    compare,
    data,
    decisions,
    games,
    kernel,
    measure,
    person,
    power,
    prompted,
    registered,
    report,
    run,
    score,
    split,
    steps,
)
from zoon.pilot import budget as pilot_budget
from zoon.pilot import clients, prices

ROOT = Path(__file__).resolve().parents[1]
REGISTRATION = (ROOT / "interaction/registration.md").read_text()
TEXT = " ".join(REGISTRATION.split())
# Dates and version identifiers are single tokens, as are scientific literals.
NUMBER = re.compile(
    r"\d{4}-\d{2}-\d{2}|\d+(?:\.\d+){2,}|"
    r"\d+(?:[,_]\d+)*(?:\.\d+)?(?:e[+-]?\d+)?"
)


class Row(NamedTuple):
    fragment: str
    values: tuple[object, ...]
    occurrences: int = 1


class Exemption(NamedTuple):
    fragment: str
    reason: str
    occurrences: int = 1


def numbers(fragment: str) -> tuple[str, ...]:
    return tuple(NUMBER.findall(fragment))


def normal(value: object) -> object:
    token = str(value)
    try:
        return Decimal(token.replace(",", "").replace("_", ""))
    except ArithmeticError:
        return token


def literal_in(function: Callable[..., object], expression: str) -> tuple[str, ...]:
    """Check a calculation with inline literals and read its numeric operands."""
    tree = ast.parse(dedent(inspect.getsource(function)))
    expected = ast.parse(expression, mode="eval").body
    matches = [node for node in ast.walk(tree) if ast.dump(node) == ast.dump(expected)]
    assert len(matches) == 1, expression
    return tuple(numbers(expression))


def type_zero_seats(cell: str) -> Iterable[int]:
    game = games.GAMES[cell]
    return (seat + 1 for seat in range(game.size) if measure.seat_type(game, seat) == 0)


def rows() -> Iterable[Row]:
    setup = person.fit_setup(registered.FORMS["zoon"])
    minimum = 1 + (measure.BANDS - 1) * score.SCORING_FLOOR
    lower, upper = score.PERCENTILES
    undefined = numbers(" ".join(sorted(score.UNDEFINED_GAMES)))
    retries: list[float] = []

    def fail() -> clients.Response:
        raise clients.TransientError

    with pytest.raises(clients.StepFailure):
        clients.retry(fail, pause=retries.append)
    transport = (chat.TRANSPORT_ATTEMPTS, *chat.TRANSPORT_PAUSES)
    assert transport == (len(retries) + 1, *retries)
    assert (
        inspect.signature(clients.retry).parameters["attempts"].default == chat.TRANSPORT_ATTEMPTS
    )
    assert score.SIMULATED_GROUPS == compare.SIMULATED_GROUPS == budget.SIMULATED_GROUPS
    assert score.SCORING_FLOOR == prompted.PROMPTED_FLOOR
    assert score.RESCORING_FLOOR == person.FLOOR
    assert power.HALF_EFFECT == 0.5
    hash_bits = hashlib.sha256().digest_size * 8
    literal_in(kernel.uniform, "hashlib.sha256")
    literal_in(chat.replay_transcript, "hashlib.sha256")
    last, first = map(int, literal_in(compare.summaries, "shares[-5:].mean() - shares[:5].mean()"))
    coverage_low, coverage_high, _axis = map(
        int, literal_in(compare.coverage, "np.percentile(simulated, [5, 95], axis=0)")
    )
    decision_tolerance, _rounding_slack = literal_in(decisions.LiveClient.recorded, "0.05 + 1e-12")

    return (
        Row("first session, first 20 rounds", (games.ROUNDS,)),
        Row("over their first 20 rounds", (games.ROUNDS,)),
        Row("exactly four seats by 20 rounds", (games.ROUNDS,)),
        Row("20 rounds, or a four-player group", (games.ROUNDS,)),
        Row('"zoon-interaction-split-v1"', numbers(split.SALT)),
        Row("at most 4 attempts, with pauses of 1, 2 and 4", transport),
        Row("within 30 days", literal_in(steps.Steps.time_limit_reached, "timedelta(days=30)")),
        Row("type gap in `2-FE` and `4-FE`", undefined),
        Row("undefined for `2-FE` and `4-FE`", undefined),
        Row("512 recorded answers", (prompted.SUBSAMPLE_COUNT,)),
        Row("PROMPTED_FLOOR = 0.005", (score.SCORING_FLOOR,)),
        Row("0.005. The floor is applied", (score.SCORING_FLOOR,)),
        Row("slightly below 0.005", (score.SCORING_FLOOR,)),
        Row("below 0.005 / 1.02", (score.SCORING_FLOOR, minimum)),
        Row("floored at 0.005 and", (score.SCORING_FLOOR,)),
        Row("FLOOR = 1e-9", (score.RESCORING_FLOOR,)),
        Row("was below 0.005 before this scoring floor", (score.SCORING_FLOOR,)),
        Row("R = 10_000", (score.RESAMPLES,)),
        Row("rng = numpy.random.default_rng(20261120)", (score.SEED,), 2),
        Row("idx[g] = rng.integers(0, n_g, size=(R, n_g - 1))", (0, score.HUMAN_DEFICIT)),
        Row("human[g] = rng.integers(0, n_g, size=(R, n_g - 1))", (0, score.HUMAN_DEFICIT)),
        Row("`n_g - 1` drawn", (score.HUMAN_DEFICIT,)),
        Row("(n_g - 1) / n_g", (score.HUMAN_DEFICIT,)),
        Row("numpy.percentile(values, [2.5, 97.5])", (lower, upper), 2),
        Row("at least 0.0052 nats", (score.H2_THRESHOLD,)),
        Row("Exactly 0.0052 passes", (score.H2_THRESHOLD,)),
        Row("0.0209 with interval 0.0133 to 0.0281", power.EXPECTED_H2),
        Row("gives 0.0253", (power.EXPECTED_RESCORE,)),
        Row("simulates 100 groups per game from round 1", (score.SIMULATED_GROUPS, 1)),
        Row("arm's 100 simulated groups", (score.SIMULATED_GROUPS,)),
        Row("all 100 simulated groups per arm and game", (score.SIMULATED_GROUPS,)),
        Row("all 100 simulated groups, which equals", (score.SIMULATED_GROUPS,)),
        Row("rng.permutation(100)[:50]", (score.SIMULATED_GROUPS, score.HALF_ENSEMBLE)),
        Row("n * (n - 1)", literal_in(compare.crps, "n - 1")),
        Row(
            "rounds 16 to 20 minus that in rounds 1 to 5",
            (games.ROUNDS - last + 1, games.ROUNDS, 1, first),
        ),
        Row("the 19 steps", (games.ROUNDS - 1,)),
        Row(
            "type 0 minus type 1",
            tuple(measure.seat_type(games.GAMES["2-AI"], seat) for seat in range(2)),
        ),
        Row(
            "Type 0 is seat 1 in pairs and seats 1 and 2",
            (
                measure.seat_type(games.GAMES["2-AI"], 0),
                *type_zero_seats("2-AI"),
                *type_zero_seats("4-AI"),
            ),
        ),
        Row("at least 0.0031 and", (score.H3_THRESHOLD,)),
        Row("Exactly 0.0031 passes", (score.H3_THRESHOLD,)),
        Row("training estimate 0.0124", (power.EXPECTED_H3,)),
        Row("two-sided 95% interval", (upper - lower,)),
        Row("smaller: 0.0209 against 0.0253", (power.EXPECTED_H2[0], power.EXPECTED_RESCORE)),
        Row("| Candidate B, own and others' traces | 20 |", (registered.FORMS["zoon"].count,)),
        Row(
            "| B's twin, own trace only, channel closed | 18 |", (registered.FORMS["alone"].count,)
        ),
        Row("FIRST_CUT = 0", (person.FIRST_CUT,)),
        Row("others' traces, centred at 0.5", literal_in(person.Person.probabilities, "0.5")),
        Row("Round 1 has no trace features", (1,)),
        Row("RIDGE = 0.01", (person.RIDGE,)),
        Row("trace fractions at 0.5", (setup.starts[0][-1],)),
        Row("LOG_GAP_LIMIT = 8", (person.LOG_GAP_LIMIT,)),
        Row("MAX_ITERATIONS = 2000", (person.MAX_ITERATIONS,)),
        Row("FUNCTION_TOLERANCE = 1e-10", (person.FUNCTION_TOLERANCE,)),
        Row("`TOLERANCE = 1e-7`", (person.TOLERANCE,)),
        Row("maxls = 50", (setup.options["maxls"],)),
        Row("`1e-3`", (registered.PROBABILITY_TOLERANCE,), 2),
        Row("zero is band 0", (measure.band(0, 12),)),
        Row("whole endowment is band 4", (measure.band(12, 12),)),
        Row("is band 1; above one third", (measure.band(4, 12),)),
        Row("is band 2; above two thirds", (measure.band(8, 12),)),
        Row("below one is band 3", (measure.band(11, 12),)),
        Row(
            "Bands 0 and 4 give zero and the endowment", (measure.band(0, 12), measure.band(12, 12))
        ),
        Row("Fixed here: seed 20261120", (score.SEED,)),
        Row("with n from 0 to 99", (0, score.SIMULATED_GROUPS - 1)),
        Row(
            "100 simulated groups per game are numbered 0 to 99",
            (score.SIMULATED_GROUPS, 0, score.SIMULATED_GROUPS - 1),
        ),
        Row("Use `kernel.uniform`: SHA-256", (hash_bits,)),
        Row("lowest SHA-256 digests", (hash_bits,)),
        Row("whole-transcript SHA-256", (hash_bits,)),
        Row("shifted right 11", literal_in(kernel.uniform, "11")),
        Row("`2**53`", literal_in(kernel.uniform, "2**53")),
        Row("Model `jev-1.14.0`", numbers(prices.DECISION.model)),
        Row("which gates | `jev-1.14.0`", numbers(prices.DECISION.model)),
        Row('"Round 1: there is no earlier history."', numbers(chat.EMPTY_HISTORY)),
        Row("within 0.05 of one", (decision_tolerance,)),
        Row("SUBSAMPLE_COUNT = 512", (prompted.SUBSAMPLE_COUNT,)),
        Row('SUBSAMPLE_SALT = "interaction-recalibration-1"', numbers(prompted.SUBSAMPLE_SALT)),
        Row("PENALTY = 1e-4", (prompted.PENALTY,)),
        Row(
            "((beta - 1)**2 + sum(shifts**2))",
            (
                *literal_in(prompted.fit, "(float(numbers[0]) - 1)**2")[1:],
                *literal_in(prompted.fit, "shifts**2"),
            ),
        ),
        Row("BETA_LOWER_BOUND = 0", (prompted.BETA_LOWER_BOUND,)),
        Row("FIT_START = (1, 0, 0, 0, 0)", prompted.FIT_START),
        Row('FIT_OPTIONS = {"gtol": 1e-6, "maxiter": 1000}', tuple(prompted.FIT_OPTIONS.values())),
        Row("POLISH_STEPS = 20", (prompted.POLISH_STEPS,)),
        Row("GRADIENT_LIMIT = 1e-10", (prompted.GRADIENT_LIMIT,)),
        Row("original 512 request keys", (prompted.SUBSAMPLE_COUNT,)),
        Row("512 training decisions", (prompted.SUBSAMPLE_COUNT,)),
        Row("`gemini-4-carbon` on Vertex", numbers(chat.MODEL)),
        Row("Prices for `gemini-4-carbon`", numbers(chat.MODEL)),
        Row("temperature 1.0", (chat.TEMPERATURE,)),
        Row("at most 2048 output tokens (`chat.MAX_OUTPUT_TOKENS", (chat.MAX_OUTPUT_TOKENS,)),
        Row(
            "including the recall requests, with at most 2048 output tokens",
            (chat.MAX_OUTPUT_TOKENS,),
        ),
        Row("MAX_OUTPUT_TOKENS = 2048", (chat.MAX_OUTPUT_TOKENS,)),
        Row("Decision-model cap in US dollars: 17", (budget.DECISION_CAP,)),
        Row("recall included: 2544", (budget.chat_cap(),)),
        Row("52,024 calls", (int(spending("total", "calls")),)),
        Row("96,878,135 input tokens", (int(spending("total", "input tokens <=")),)),
        Row("4.06888167 US dollars", (spending("total", "USD <="),)),
        Row("512 recalibration calls", (int(spending("recalibration", "calls")),)),
        Row("512 disguise calls", (int(spending("disguise", "calls")),)),
        Row("44,000 closed-loop calls", (int(spending("closed loop", "calls")),)),
        Row("request has at most 4 attempts, so one pass", (transport[0],)),
        Row("plus 400 per decision call", literal_in(pilot_budget.input_tokens, "400")),
        Row("0.042 US dollars per million input tokens", (prices.DECISION.input_per_million,)),
        Row("read on 2026-11-15", (prices.DECISION.read,)),
        Row("Chat-model bound in US dollars: 2543.10329600", (spending("chat total", "USD <="),)),
        Row("on 2026-11-21 from the provider's", (chat_prices.READ,)),
        Row(
            "**Vertex prices to confirm.** 4.00 US dollars per million input tokens and "
            "20.00 US dollars per million output tokens",
            (chat_prices.HIGH.input_per_million, chat_prices.HIGH.output_per_million),
        ),
        Row("**Vertex read date to confirm.** 2026-11-21", (chat_prices.READ,)),
        Row("2026-12-01; the bound uses the higher price", (chat_prices.HIGH_FROM,)),
        Row("lower price runs through 2026-11-30", (chat_prices.LOW_THROUGH,)),
        Row('LOW_THROUGH = "2026-11-30"', (chat_prices.LOW_THROUGH,)),
        Row("DECISION_CAP_MULTIPLE = 4", (budget.DECISION_CAP_MULTIPLE,)),
        Row("`1e-12` in every component", literal_in(report.prompted_matches, "1e-12")),
        Row("the 100 registered groups", (score.SIMULATED_GROUPS,)),
        Row("For group 0 of each game", literal_in(report.null_checks, "'|0'")),
        Row("below 0.005 before the H2 floor", (score.SCORING_FLOOR, 2)),
        Row("central 90% of that arm", (coverage_high - coverage_low,)),
        Row("Coverage is the central 90%", (coverage_high - coverage_low,)),
        Row("95th percentiles", (coverage_high,)),
        Row("prompted.DISGUISE = 10", (prompted.DISGUISE,)),
        Row("0.5 * sum(abs(p_disguised - p_original))", literal_in(run.Run.calibrate, "0.5")),
        Row("the same 0.005 floor", (score.SCORING_FLOOR,)),
        Row("is 0.0052 nats per decision", (score.H2_THRESHOLD,)),
        Row("stays 0.0031", (score.H3_THRESHOLD,)),
        Row("estimate 0.0209 under", (power.EXPECTED_H2[0],)),
    )


def spending(step: str, metric: str) -> str:
    # The full budget test regenerates this record from the same training data.
    paste = (ROOT / "docs/interaction/prompted.md").read_text().rsplit("\n```\n", 2)[-2]
    found = re.search(rf"^\[{step}\].*?{re.escape(metric)}\s*=?\s*([\d.]+)", paste, re.M)
    assert found, (step, metric)
    return found[1]


# The scan also checks these fragments when the training artifact is absent.
METADATA_FRAGMENTS = (
    "gives 210 training groups and 143 held-out groups",
    "on all 210 training groups",
    "computed on all 143 held-out groups",
    "the 143 pinned by the split",
    "111 pairs and 32 groups",
    "hence 7,000 decisions",
    "All 7,000 decisions count",
    "mean over the 7,000 decisions",
    "/ 7000",
    "7,000 open-loop calls",
    "210 to 143 groups",
)


def counts() -> Iterable[Row]:
    require_training()
    held = data.held_out_counts()
    total = sum(held.values())
    training = len(data.load())
    pairs = sum(value for cell, value in held.items() if games.GAMES[cell].size == 2)
    fours = total - pairs
    decisions = sum(games.ROUNDS * games.GAMES[cell].size * value for cell, value in held.items())
    values = (
        (training, total),
        (training,),
        (total,),
        (total,),
        (pairs, fours),
        (decisions,),
        (decisions,),
        (decisions,),
        (decisions,),
        (decisions,),
        (training, total),
    )
    return tuple(
        Row(fragment, value) for fragment, value in zip(METADATA_FRAGMENTS, values, strict=True)
    )


# Some registered quantities are spelled out rather than written as digits.
WORD_NUMBERS = {
    "zero": 0,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "eight": 8,
    "ten": 10,
    "eleven": 11,
    "seven": 7,
    "fifth": 5,
    "fifths": 5,
    "quarter": 0.25,
}


def word_rows() -> Iterable[Row]:
    return (
        Row("groups of two and four", tuple(sorted({game.size for game in games.GAMES.values()}))),
        Row("the eight linear public goods games", (len(games.GAMES),)),
        Row(
            "holds out the first two fifths", (split.HELD_OUT_NUMERATOR, split.HELD_OUT_DENOMINATOR)
        ),
        Row("three unusable replies", (chat.REPLY_ATTEMPTS,), 3),
        Row("no more than three attempts", (chat.REPLY_ATTEMPTS,)),
        Row("every arm's five probabilities", (measure.BANDS,)),
        Row(
            "The fair score needs at least two simulated values", literal_in(compare.crps, "n < 2")
        ),
        Row("the five summaries", (len(compare.SUMMARIES),)),
        Row("the five declared", (len(prompted.ANSWERS),)),
        Row("over all five shifts", (len(prompted.Recalibration(1).shifts),)),
        Row("four free shifts", (len(prompted.Recalibration(1).free_shifts),)),
        Row("the recalibration's five numbers", (len(prompted.Recalibration(1).numbers),)),
        Row("once for each of the eight games", (len(games.GAMES),)),
        Row("four times its bound", (budget.DECISION_CAP_MULTIPLE,)),
        Row("zero per million output tokens", (prices.DECISION.output_per_million,)),
        Row(
            "the first eight bytes",
            literal_in(kernel.uniform, "hashlib.sha256(key.encode()).digest()[:8]")[-1:],
        ),
        Row("the fifth and 95th percentiles", (5,)),
        Row("the four gating comparisons", (2 * (len(registered.FORMS) + 1 - 1),)),
        Row("under the seven-game fits, beside", (len(games.GAMES) - 1,)),
        Row("under the seven-game fits and the difference", (len(games.GAMES) - 1,)),
        Row("multiplied by ten", (prompted.DISGUISE,)),
        Row("exchange rate divided by ten", (prompted.DISGUISE,)),
    )


def test_spelled_out_registration_numbers_match_code() -> None:
    for fragment, expected, occurrences in word_rows():
        positions(fragment, occurrences, re.compile(r"[a-z]+", re.I))
        found = tuple(
            WORD_NUMBERS[word]
            for word in re.findall(r"[a-z]+", fragment.casefold())
            if word in WORD_NUMBERS
        )
        assert tuple(map(normal, found)) == tuple(map(normal, expected)), fragment


# The numeric pieces of these exact fragments describe records or document labels.
NON_CONSTANTS = (
    Exemption("H2", "hypothesis identifier", 26),
    Exemption("H3", "hypothesis identifier", 17),
    Exemption("CC BY 4.0", "source licence version"),
    Exemption("reports as 0.00", "example of a rounded answer"),
    Exemption("0.782 for H2 and 0.737", "historical estimates quoted from candidates.md"),
    Exemption("about 3e-4", "observed earlier refit drift"),
    Exemption('1. "Nothing"', "answer list numbering"),
    Exemption('2. "Some, up to a third"', "answer list numbering"),
    Exemption('3. "More than a third, up to two thirds"', "answer list numbering"),
    Exemption('4. "More than two thirds but not all"', "answer list numbering"),
    Exemption('5. "All"', "answer list numbering"),
    Exemption("instructions/sha256.json", "instruction digest filename"),
    Exemption("on 2026-11-20", "historical decision probe date"),
    Exemption("on 2026-11-21 with the four committed", "historical decision format check date"),
    Exemption("On 2026-11-21 four candidate chat models", "historical chat probe date"),
    Exemption(
        "`gemini-4-hydrogen`, `gemini-4-argon`, `gemini-4-neon`, `gemini-4-carbon`",
        "historical model identifiers",
    ),
    Exemption("`gemini-4-carbon` was chosen", "historical model selection"),
    Exemption("4 refused calls, then 4 answered calls", "historical chat probe counts"),
    Exemption("temperature 0: 24 answered calls", "historical probe setting and count"),
    Exemption("That is 28 answered calls", "historical chat probe total"),
    Exemption("even at temperature 0", "historical probe setting"),
    Exemption("Later on 2026-11-21", "historical chat format check date"),
    Exemption(
        "at most 256 output tokens, the limit first chosen: 12 calls",
        "historical format check setting and count",
    ),
    Exemption("All 12 replies were usable whole numbers", "historical format check usable replies"),
    Exemption("from 45 to 111", "historical format check thinking-token range"),
    Exemption("On 2026-11-21 two further calls", "historical reply-shape probe date"),
    Exemption("second run of the same 12 calls", "historical output-limit probe count"),
    Exemption(
        "most 256 output tokens returned 2 empty replies, each with 253",
        "historical output-limit setting and observations",
    ),
    Exemption(
        "sent 10 times each with at most 4096 output tokens",
        "historical output-limit repetition and setting",
    ),
    Exemption("all 40 replies were usable", "historical output-limit usable replies"),
    Exemption("in one reply was 384", "historical output-limit token maximum"),
    Exemption(
        "set to 2048 and the 12 calls were run again at it: all 12 replies",
        "historical output-limit setting and counts",
    ),
    Exemption("in one reply was 359", "historical output-limit token maximum"),
    Exemption("These 64 calls", "historical output-limit probe total"),
    Exemption("1. `python -m zoon.interaction.run calibrate`", "step list numbering"),
    Exemption("2. `python -m zoon.interaction.run closed-loop`", "step list numbering"),
    Exemption("3. `python -m zoon.interaction.run recall`", "step list numbering"),
    Exemption("4. `python -m zoon.interaction.run held-out`", "step list numbering"),
    Exemption("5. `python -m zoon.interaction.run report`", "step list numbering"),
)


def positions(
    fragment: str, occurrences: int, pattern: re.Pattern[str] = NUMBER
) -> set[tuple[int, int]]:
    matches = list(re.finditer(re.escape(fragment), TEXT, re.IGNORECASE))
    assert len(matches) == occurrences, (fragment, occurrences, len(matches))
    return {
        (match.start() + token.start(), match.start() + token.end())
        for match in matches
        for token in pattern.finditer(fragment)
    }


def test_registration_numbers_match_code() -> None:
    for fragment, expected, occurrences in rows():
        assert tuple(map(normal, numbers(fragment))) == tuple(map(normal, expected)), fragment
        positions(fragment, occurrences)


def test_registration_group_counts_match_training_metadata() -> None:
    for fragment, expected, occurrences in counts():
        assert tuple(map(normal, numbers(fragment))) == tuple(map(normal, expected)), fragment
        positions(fragment, occurrences)


def test_registration_lists_every_numeric_token() -> None:
    fragments = [(row.fragment, row.occurrences) for row in (*rows(), *power_rows())]
    fragments.extend((fragment, 1) for fragment in METADATA_FRAGMENTS)
    fragments.extend((row.fragment, row.occurrences) for row in NON_CONSTANTS)
    covered = {span for fragment, count in fragments for span in positions(fragment, count)}
    unlisted = [
        TEXT[max(0, match.start() - 22) : match.end() + 24]
        for match in NUMBER.finditer(TEXT)
        if match.span() not in covered
    ]
    assert not unlisted, unlisted


def power_rows() -> Iterable[Row]:
    paste = (ROOT / "docs/interaction/power.md").read_text().split("\n```\n")[1]
    metrics = (
        "coverage of the trial expectation",
        "pass at zero",
        "pass at half the out-of-fold effect",
        "pass at the out-of-fold effect",
    )
    assert "| Hypothesis | " + " | ".join(name.capitalize() for name in metrics) + " |" in TEXT
    for hypothesis in ("H2", "H3"):
        recorded = dict(re.findall(rf"^\[{hypothesis}\] (.+) = (.+)$", paste, re.M))
        values = [recorded[metric] for metric in metrics]
        fragment = "| " + " | ".join((hypothesis, *values)) + " |"
        yield Row(fragment, tuple(number for value in values for number in numbers(value)))


def test_registration_power_quotes_the_recorded_output() -> None:
    table = REGISTRATION.split("| Hypothesis |", 1)[1].split("\n\n", 1)[0]
    rows_in_table = table.splitlines()[2:]
    assert rows_in_table == [row.fragment for row in power_rows()]
