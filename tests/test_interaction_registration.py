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
    r"\d+(?:[,_]\d+)*(?:\.\d+)?(?:e[+-]?\d+)?",
    re.ASCII,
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


def coverage_percentiles() -> tuple[int, int]:
    lower, upper, _axis = literal_in(compare.coverage, "np.percentile(simulated, [5, 95], axis=0)")
    return int(lower), int(upper)


def display_first_round() -> int:
    # The kernel starts at the first index of range(ROUNDS). The prose is one-based,
    # like the displayed request headings. The initial person state has no traces.
    literal_in(kernel.play, "range(ROUNDS)")
    literal_in(person.Person.probabilities, "c.phase_size if state.seen else 0")
    assert not person.State().seen and not person.State().traces
    return int(literal_in(prompted.request, "enumerate(view.history, 1)")[0])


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
    coverage_low, coverage_high = coverage_percentiles()
    first_round = display_first_round()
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
        Row("was below 0.005 before", (score.SCORING_FLOOR,), 2),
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
        Row("simulates 100 groups per game from round 1", (score.SIMULATED_GROUPS, first_round)),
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
        Row("Round 1 has no trace features", (first_round,)),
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
        Row("is band 1; above", (measure.band(4, 12),)),
        Row("is band 2; above", (measure.band(8, 12),)),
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
        Row("the 44,000 one-at-a-time calls", (int(spending("chat closed loop", "calls")),)),
        Row("request has at most 4 attempts, so one pass", (transport[0],)),
        Row("plus 400 per decision call", literal_in(pilot_budget.input_tokens, "400")),
        Row("0.042 US dollars per million input tokens", (prices.DECISION.input_per_million,)),
        Row("read on 2026-11-15", (prices.DECISION.read,)),
        Row("Chat-model bound in US dollars: 2543.10329600", (spending("chat total", "USD <="),)),
        Row("on 2026-11-21 from the provider's", (chat_prices.READ,)),
        Row(
            "4.00 US dollars per million input tokens and "
            "20.00 US dollars per million output tokens",
            (chat_prices.HIGH.input_per_million, chat_prices.HIGH.output_per_million),
        ),
        Row("2026-12-01; the bound uses the higher price", (chat_prices.HIGH_FROM,)),
        Row("lower price runs through 2026-11-30", (chat_prices.LOW_THROUGH,)),
        Row('LOW_THROUGH = "2026-11-30"', (chat_prices.LOW_THROUGH,)),
        Row("DECISION_CAP_MULTIPLE = 4", (budget.DECISION_CAP_MULTIPLE,)),
        Row("`1e-12` in every component", literal_in(report.prompted_matches, "1e-12")),
        Row("the 100 registered groups", (score.SIMULATED_GROUPS,)),
        Row("For group 0 of each game", literal_in(report.null_checks, "'|0'")),
        Row("central 90% of that arm", (coverage_high - coverage_low,)),
        Row("Coverage is the central 90%", (coverage_high - coverage_low,)),
        Row("the fifth and 95th percentiles", (coverage_high,)),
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
    **dict(
        zip(
            (
                "zero",
                "one",
                "two",
                "three",
                "four",
                "five",
                "six",
                "seven",
                "eight",
                "nine",
                "ten",
                "eleven",
                "twelve",
            ),
            range(13),
            strict=True,
        )
    ),
    **dict(
        zip(
            ("twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"),
            range(20, 100, 10),
            strict=True,
        )
    ),
    "hundred": 100,
    "thousand": 1000,
    "half": 0.5,
    "third": 3,
    "thirds": 3,
    "quarter": 4,
    "quarters": 4,
    "fifth": 5,
    "fifths": 5,
    "twice": 2,
    "double": 2,
}
WORD = re.compile(r"\b(?:" + "|".join(WORD_NUMBERS) + r")\b", re.IGNORECASE)
HELD_OUT_WORDS = "the games with ten or eleven groups"


def threshold_divisor(estimate: str, threshold: float) -> int:
    # The registration expresses the threshold to the same four decimal places
    # as the training estimate in the power output.
    divisor = round(float(estimate) / threshold)
    assert float(f"{float(estimate) / divisor:.4f}") == threshold
    return divisor


def word_rows() -> Iterable[Row]:
    lower, _upper = coverage_percentiles()
    cut_one = literal_in(measure.band, "Fraction(1, 3)")
    cut_two = literal_in(measure.band, "Fraction(2, 3)")
    setup = person.fit_setup(registered.FORMS["zoon"])
    four_seats = games.GAMES["4-AI"].size
    pairs = games.GAMES["2-AI"].size
    half = score.HALF_ENSEMBLE / score.SIMULATED_GROUPS
    comparators = len(registered.FORMS)
    zero_lower = literal_in(score.comparison_passes, "lowers > 0")
    start_attempt, _increment = literal_in(chat.Session.decision, "range(1, REPLY_ATTEMPTS + 1)")
    instruction_count = len(tuple((ROOT / "interaction/instructions").glob("*.txt")))
    return (
        Row("above zero", zero_lower, 3),
        Row("exactly zero fails", zero_lower, 2),
        Row("32 groups of four", (four_seats,)),
        Row("a four-player group does not have exactly four seats", (four_seats, four_seats)),
        Row("the flag applies to all three classes", (len(chat.CHAT_REQUEST_FAILURES),)),
        Row("the three-reply rule", (chat.REPLY_ATTEMPTS,), 2),
        Row("group of four carries twice", (four_seats, four_seats // pairs)),
        Row("two H2 differences", (comparators,), 2),
        Row("Drawing one fewer group", (score.HUMAN_DEFICIT,)),
        Row("draw one fewer human group", (score.HUMAN_DEFICIT,)),
        Row(
            "to four decimal places",
            literal_in(power.formatted, 'f"{label} = {point:.4f} [{low:.4f}, {high:.4f}]"')[:1],
        ),
        Row("seats 1 and 2 in groups of four", (four_seats,)),
        Row("mean of those five means", (len(compare.SUMMARIES),)),
        Row("half-ensemble", (half,), 2),
        Row("Half of an ensemble drawn", (half,)),
        Row("the same half is used", (half,)),
        Row("Pass at zero", (power.NULL_EFFECT,)),
        Row("Pass at half the out-of-fold effect", (power.HALF_EFFECT,)),
        Row("the two comparisons together", (comparators,)),
        Row("their product and four seats", (four_seats,)),
        Row("an analytic gradient and one start", (len(setup.starts),)),
        Row("weights and log gaps start at zero", (setup.starts[0][0],)),
        Row("fractions by zero and one", setup.bounds[-1]),
        Row("zero is band 0", literal_in(measure.band, "points == 0")),
        Row("Bands 0 and 4 give zero", (kernel.Amounts({}).draw(12, 0, 0.5),)),
        Row("from zero to E", (chat.points("0", 12),)),
        Row("consecutive from one", (start_attempt,)),
        Row("third unusable reply", (chat.REPLY_ATTEMPTS,)),
        Row("four times the bound", (budget.DECISION_CAP_MULTIPLE,)),
        Row("Output costs zero", (prices.DECISION.output_per_million,)),
        Row("eight rendered instructions", (instruction_count,), 2),
        Row("the fifth is minus their sum", (len(prompted.Recalibration(1).shifts),)),
        Row("seat's five probabilities are compared", (measure.BANDS,)),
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
        Row("the fifth and 95th percentiles", (lower,)),
        Row("the four gating comparisons", (2 * (len(registered.FORMS) + 1 - 1),)),
        Row("under the seven-game fits, beside", (len(games.GAMES) - 1,)),
        Row("under the seven-game fits and the difference", (len(games.GAMES) - 1,)),
        Row("multiplied by ten", (prompted.DISGUISE,)),
        Row("exchange rate divided by ten", (prompted.DISGUISE,)),
        Row(
            "a quarter of the training estimate of `zoon`",
            (threshold_divisor(power.EXPECTED_H2[0], score.H2_THRESHOLD),),
        ),
        Row(
            "a quarter of the training estimate 0.0124",
            (threshold_divisor(power.EXPECTED_H3, score.H3_THRESHOLD),),
        ),
        Row("Each phase has three log gaps", literal_in(person.Person.probabilities, "phase[-3:]")),
        Row("at most one third", cut_one),
        Row("above one third and at most two thirds", (*cut_one, *cut_two)),
        Row("above two thirds", cut_two),
        Row("characters divided by three", literal_in(pilot_budget.input_tokens, "3")),
    )


def check_word_row(row: Row) -> None:
    fragment, expected, occurrences = row
    positions(fragment, occurrences, WORD)
    found = (WORD_NUMBERS[token.casefold()] for token in WORD.findall(fragment))
    assert tuple(map(normal, found)) == tuple(map(normal, expected)), fragment


def test_spelled_out_registration_numbers_match_code() -> None:
    for row in word_rows():
        check_word_row(row)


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
    Exemption(
        "On 2026-12-03 the decision model was sent the four committed format-check requests "
        "once, and all four replies were usable. The chat model was sent the 12 format-check "
        "calls once, and all 12 replies were usable, with at most 297 thinking tokens in one "
        "reply. A second run of the same 12 ended in a transport interruption and printed "
        "nothing, so the number of its calls that were answered is unknown. One committed "
        "first-round request and one twentieth-round request were then sent with timing "
        "recorded. Of 4 requests under the client's 30-second limit, 3 were answered, 5 "
        "attempts timed out, and one request failed all four attempts. All 5 requests under a "
        "240-second limit were answered, in 3.7 to 53.6 seconds. There were also 3 model metadata "
        "requests.",
        "historical format and timing probes",
    ),
    Exemption("format-check-decision-2026-12-03.txt", "probe record filename", 2),
    Exemption("format-check-chat-2026-12-03.txt", "probe record filename", 2),
    Exemption("chat-latency-2026-12-03.txt", "probe record filename", 2),
    Exemption(
        "On 2026-12-03, individual replies took about 3 to 54 seconds against the client's "
        "30-second limit, and one request failed all four attempts.",
        "historical timing probe results",
    ),
    Exemption("the 44,000 one-at-a-time calls", "request granularity"),
    Exemption("was read on 2026-12-03", "Vertex pricing source read date"),
    Exemption("standard tier for `gemini-4-carbon`", "Vertex model identifier"),
    Exemption("4.40 and 22.00 on non-global endpoints", "unused non-global Vertex rates"),
    Exemption("1. `python -m zoon.interaction.run calibrate`", "step list numbering"),
    Exemption("2. `python -m zoon.interaction.run closed-loop`", "step list numbering"),
    Exemption("3. `python -m zoon.interaction.run recall`", "step list numbering"),
    Exemption("4. `python -m zoon.interaction.run held-out`", "step list numbering"),
    Exemption("5. `python -m zoon.interaction.run report`", "step list numbering"),
)


# Exact uses in prose, quotations and identifiers that do not state code constants.
WORD_EXEMPTIONS = (
    Exemption("Where the two differ", "refers to the design note and the registration"),
    Exemption("Each has one verdict", "description of a verdict field"),
    Exemption("against one prompt to one model", "scope of the comparison"),
    Exemption("at one university", "study population"),
    Exemption("one-step prediction", "name of the prediction task"),
    Exemption("or any one is unreadable", "unreadability applies to any group"),
    Exemption("whole number from zero to the seat's endowment", "describes a valid contribution"),
    Exemption("replies for one decision", "scope of the reply limit"),
    Exemption("including this one", "refers to the last recorded failure"),
    Exemption("at most one ending event", "one record per step by construction"),
    Exemption("a later step has recorded one", "refers to a recorded cause"),
    Exemption("the handler's one normal save", "describes the failure handler"),
    Exemption("summary where one is defined", "refers to a summary"),
    Exemption("half the decision model's reporting step", "ratio to provider reply precision"),
    Exemption("One group's value", "table heading"),
    Exemption("half[g][r]", "pseudocode variable name", 4),
    Exemption("Every arm uses the same one", "refers to the shared sample"),
    Exemption("score as the full one", "refers to the full ensemble"),
    Exemption("roughly double the simulation variance", "sampling variance approximation"),
    Exemption("gives half-effect power", "historical power calculation"),
    Exemption("two-sided 95% interval excluding zero", "historical power calculation"),
    Exemption("as half the estimated training effect", "historical power alternative"),
    Exemption("is the binding one", "refers to the interval condition"),
    Exemption("not at zero, and then moves", "describes how the first observation is used"),
    Exemption("zero-based in this key", "convention for key indices"),
    Exemption("and `Amounts.draw` turns one into points", "refers to a uniform draw"),
    Exemption("one question per call", "describes the structure of a rendered request"),
    Exemption("`PAIR` or `FOUR`", "instruction template identifiers"),
    Exemption("probabilities rounded to two decimal places", "provider reply precision"),
    Exemption("within 0.05 of one", "probabilities normalise to unity"),
    Exemption("Seat is zero-based", "convention for subsample indices"),
    Exemption("round starts at one", "convention for subsample indices"),
    Exemption("the one-sided gradient", "name of an optimiser test"),
    Exemption(
        "requests share one recorded answer", "one response per unique request by construction"
    ),
    Exemption("and below one is band 3", "upper normalised endpoint"),
    Exemption("one recorded run", "description of the power note"),
    Exemption("format-check requests twice, four calls each time", "historical decision probes"),
    Exemption(
        "All eight replies were usable five-band distributions", "historical decision probes"
    ),
    Exemption("Each was sent one toy question", "historical chat probe request"),
    Exemption("Each was then sent two requests", "historical chat probe requests"),
    Exemption("a twentieth round, three times each", "historical chat probe repetition"),
    Exemption("All four answered the first round", "historical chat probe result"),
    Exemption("the two that reported no thinking tokens", "historical chat probe result"),
    Exemption("two games' committed made-up requests, three times each", "historical format check"),
    Exemption("Three reported thinking tokens", "historical format check result"),
    Exemption("the others were printed as zero", "historical format check result"),
    Exemption(
        "one toy question and one committed made-up request", "historical reply-shape probes"
    ),
    Exemption("same four requests were then sent", "historical output-limit probes"),
    Exemption("most thinking tokens in one reply was", "historical output-limit maxima", 2),
    Exemption("It plays one seat at a time", "request granularity"),
    Exemption("Answer with one whole number", "quoted request wording"),
    Exemption("append one `\\n`", "describes a literal separator"),
    Exemption("uses one verified copy", "describes transcript verification"),
    Exemption("reply for one decision", "scope of the reply limit"),
    Exemption("first entry with spending zero", "initial spending before any reply"),
    Exemption("counts one attempt for each request", "budget calculation convention"),
    Exemption("one pass through every step", "budget calculation scope"),
    Exemption("column assumes one per call", "illustrative output assumption"),
    Exemption("for one pass, including the recall requests", "budget calculation scope"),
    Exemption("its one-pass bound", "budget calculation scope"),
    Exemption("the one change to a transcript", "operator repair boundary"),
    Exemption("Only one command may hold the run lock", "describes an exclusive lock"),
    Exemption("The two null-interaction checks", "description of the report's checks"),
    Exemption("with the others' weight set to zero", "description of the null condition"),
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
    four_player_counts = {
        count for game, count in data.held_out_counts().items() if games.GAMES[game].size == 4
    }
    check_word_row(Row(HELD_OUT_WORDS, tuple(sorted(four_player_counts))))


def test_registration_lists_every_numeric_token() -> None:
    fragments = [(row.fragment, row.occurrences) for row in (*rows(), *power_rows())]
    fragments.extend((fragment, 1) for fragment in METADATA_FRAGMENTS)
    fragments.extend((row.fragment, row.occurrences) for row in NON_CONSTANTS)
    covered = {span for fragment, count in fragments for span in positions(fragment, count)}
    assert_all_listed(NUMBER, covered)


def assert_all_listed(pattern: re.Pattern[str], covered: set[tuple[int, int]]) -> None:
    unlisted = [
        TEXT[max(0, match.start() - 22) : match.end() + 24]
        for match in pattern.finditer(TEXT)
        if match.span() not in covered
    ]
    assert not unlisted, unlisted


def test_registration_lists_every_number_word() -> None:
    fragments = [(row.fragment, row.occurrences) for row in word_rows()]
    fragments.extend((row.fragment, row.occurrences) for row in (*NON_CONSTANTS, *WORD_EXEMPTIONS))
    fragments.append((HELD_OUT_WORDS, 1))
    covered = {span for fragment, count in fragments for span in positions(fragment, count, WORD)}
    assert_all_listed(WORD, covered)


def test_registration_uses_only_ascii_numeric_characters() -> None:
    forbidden = [char for char in REGISTRATION if not char.isascii() and char.isnumeric()]
    assert not forbidden, forbidden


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
