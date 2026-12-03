"""Show each variant to each person, rate what they wrote, and summarise."""

import json
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, cast

import numpy as np
import numpy.typing as npt

from zoon.audience.model import Model, Request, Scorer, Store, ask_all
from zoon.audience.scenario import Person, Scenario

Floats = npt.NDArray[np.float64]
POINTS = np.arange(1.0, 6.0)
BATCH = 10
THEME_KEYS = ("for", "against", "notable")
RATING_QUESTION = "Which point of the scale would the person who wrote this answer choose?"


def person_system(person: Person) -> str:
    return (
        "You are taking part in a study of how people react to things they come across. "
        f"You are this person: {person.description}\n\n"
        "Answer as this person honestly would, in their own voice. That may be enthusiasm, "
        "indifference, doubt or dislike. Use two or three plain sentences in English. "
        "Do not describe yourself and do not mention the study."
    )


def person_prompt(scenario: Scenario, text: str) -> str:
    parts = [scenario.setting.strip(), text.strip(), scenario.asked]
    return "\n\n".join(part for part in parts if part)


def rater_system(scenario: Scenario) -> str:
    scale = ", ".join(f"{i} = {label}" for i, label in enumerate(scenario.labels, 1))
    return (
        "You score written survey answers. People were shown something and asked: "
        f"'{scenario.asked}' The scale is {scale}. For each numbered answer give five "
        "probabilities, one per scale point from 1 to 5, that sum to 1: how likely it is "
        "that the person who wrote the answer would choose that point. Judge only what the "
        "answer says. Reply with JSON only: a list holding one list of five numbers per "
        "answer, in the order of the answers."
    )


def rating_input(scenario: Scenario, answer: str) -> str:
    """What a scorer reads: the question people were asked and one answer, nothing else."""
    return (
        f"People were shown something and asked: '{scenario.asked}'\nOne person answered:\n{answer}"
    )


@dataclass(frozen=True)
class _Scored:
    """A scorer taking requests like a model: the prompt is the text to rate."""

    scorer: Scorer
    levels: tuple[str, ...]

    @property
    def name(self) -> str:
        return self.scorer.name

    def __call__(self, system: str, prompt: str) -> str:
        return json.dumps([self.scorer.score(prompt, RATING_QUESTION, self.levels)])


def themes_system(scenario: Scenario) -> str:
    return (
        "You read the answers a group of people gave after being shown the same thing and "
        f"asked: '{scenario.asked}' Each answer starts with the kind of person in square "
        "brackets. Reply with JSON only, an object with three keys. 'for': up to three "
        "short reasons people gave in favour. 'against': up to three short reasons people "
        "gave against it or for not caring. 'notable': up to two points that one kind of "
        "person raised and the others did not, naming the kind. Use only what the answers say."
    )


def _json(text: str, opening: str, closing: str) -> object:
    start, end = text.find(opening), text.rfind(closing)
    if start < 0 or end <= start:
        raise ValueError("no JSON in the reply")
    try:
        return json.loads(text[start : end + 1])
    except json.JSONDecodeError as error:
        raise ValueError(f"unreadable JSON in the reply: {error}") from error


def parse_ratings(text: str, count: int) -> Floats:
    """Read `count` rows of five probabilities; refuse anything else."""
    try:
        rows = np.array(_json(text, "[", "]"), dtype=float)
    except (TypeError, ValueError) as error:
        raise ValueError(f"ratings are not a table of numbers: {error}") from error
    if rows.shape != (count, 5) or not np.isfinite(rows).all() or (rows < 0).any():
        raise ValueError(f"expected {count} rows of five non-negative numbers")
    totals = rows.sum(axis=1, keepdims=True)
    if (np.abs(totals - 1) > 0.05).any():
        raise ValueError("each row must sum to 1")
    return rows / totals


def parse_themes(text: str) -> dict[str, list[str]]:
    raw = _json(text, "{", "}")
    if not isinstance(raw, dict):
        raise ValueError("themes are not an object")
    data = cast(dict[str, Any], raw)
    themes: dict[str, list[str]] = {}
    for key in THEME_KEYS:
        value = data.get(key, [])
        if not isinstance(value, list):
            raise ValueError(f"'{key}' is not a list")
        themes[key] = [str(item) for item in cast(list[Any], value)]
    return themes


@dataclass(frozen=True)
class Study:
    scenario: Scenario
    people: tuple[Person, ...]
    answers: tuple[tuple[str, ...], ...]  # person by variant
    ratings: Floats  # person by variant by scale point
    themes: dict[str, dict[str, list[str]]]
    model: str

    @property
    def expected(self) -> Floats:
        """Each person's mean rating of each variant, from 1 to 5."""
        return self.ratings @ POINTS

    def summary(self, resamples: int = 2000) -> dict[str, Any]:
        labels = list(self.scenario.variants)
        expected, count = self.expected, len(self.people)
        rng = np.random.default_rng(self.scenario.seed)
        draws = rng.integers(0, count, (resamples, count))
        resampled = expected[draws].mean(axis=1)  # resample by variant

        def interval(values: Floats) -> tuple[float, float]:
            low, high = np.percentile(values, [2.5, 97.5])
            return round(float(low), 3), round(float(high), 3)

        variants: dict[str, Any] = {}
        differences: dict[str, Any] = {}
        quotes: dict[str, Any] = {}
        for v, label in enumerate(labels):
            shares = self.ratings[:, v, :].mean(axis=0)
            low, high = interval(resampled[:, v])
            variants[label] = {
                "mean": round(float(expected[:, v].mean()), 3),
                "low": low,
                "high": high,
                "shares": [round(float(share), 3) for share in shares],
                "favourable": round(float(shares[3:].sum()), 3),
                "unfavourable": round(float(shares[:2].sum()), 3),
            }
            if v:
                low, high = interval(resampled[:, v] - resampled[:, 0])
                differences[label] = {
                    "against": labels[0],
                    "difference": round(float((expected[:, v] - expected[:, 0]).mean()), 3),
                    "low": low,
                    "high": high,
                }
            order = np.argsort(expected[:, v], kind="stable")
            picks = dict.fromkeys(int(i) for i in (order[-1], order[count // 2], order[0]))
            quotes[label] = [
                {
                    "person": self.people[i].number,
                    "segment": self.people[i].segment,
                    "rating": round(float(expected[i, v]), 2),
                    "answer": self.answers[i][v],
                }
                for i in picks
            ]
        segments: dict[str, Any] = {}
        for segment in self.scenario.audience:
            rows = [i for i, person in enumerate(self.people) if person.segment == segment.name]
            segments[segment.name] = {
                "people": len(rows),
                "means": {
                    label: round(float(expected[rows, v].mean()), 3) if rows else None
                    for v, label in enumerate(labels)
                },
            }
        return {
            "scenario": self.scenario.to_dict(),
            "model": self.model,
            "people": count,
            "labels": list(self.scenario.labels),
            "variants": variants,
            "differences": differences,
            "segments": segments,
            "themes": self.themes,
            "quotes": quotes,
        }

    def records(self) -> list[dict[str, Any]]:
        """Every person, what they read and wrote, and how it was rated."""
        labels = list(self.scenario.variants)
        return [
            {
                "person": person.number,
                "segment": person.segment,
                "description": person.description,
                "variant": label,
                "answer": self.answers[i][v],
                "ratings": [round(float(p), 4) for p in self.ratings[i, v]],
            }
            for i, person in enumerate(self.people)
            for v, label in enumerate(labels)
        ]


def run(
    scenario: Scenario,
    model: Model,
    *,
    store: Store | None = None,
    workers: int = 6,
    rater: Scorer | None = None,
    themes: bool = True,
    progress: Callable[[str, int, int], None] | None = None,
) -> Study:
    """`rater` rates each answer on its own; without one, `model` rates them ten at a time."""

    def step(name: str) -> Callable[[int, int], None] | None:
        if progress is None:
            return None
        report = progress
        return lambda done, total: report(name, done, total)

    people = scenario.panel()
    labels = list(scenario.variants)
    cells = [(i, v) for i in range(len(people)) for v in range(len(labels))]

    written = ask_all(
        model,
        [
            Request(
                f"person {people[i].number}|{labels[v]}",
                person_system(people[i]),
                person_prompt(scenario, scenario.variants[labels[v]]),
            )
            for i, v in cells
        ],
        store=store,
        workers=workers,
        progress=step("reactions"),
    )

    # Whoever rates sees the answers in a mixed order and is not told which variant each followed.
    order = [int(k) for k in np.random.default_rng(scenario.seed).permutation(len(cells))]
    size = BATCH if rater is None else 1
    batches = [order[start : start + size] for start in range(0, len(order), size)]
    if rater is None:
        judge: Model = model
        system = rater_system(scenario)
        prompts = ["\n".join(f"{n}. {written[k]}" for n, k in enumerate(b, 1)) for b in batches]
    else:
        judge = _Scored(rater, tuple(scenario.labels))
        system = "\n".join([RATING_QUESTION, *scenario.labels])  # keys the stored ratings
        prompts = [rating_input(scenario, written[k]) for (k,) in batches]
    requests = [Request(f"rate {n}", system, prompt) for n, prompt in enumerate(prompts)]
    sizes = {request.tag: len(batch) for request, batch in zip(requests, batches, strict=True)}
    replies = ask_all(
        judge,
        requests,
        store=store,
        workers=workers,
        accept=lambda request, text: parse_ratings(text, sizes[request.tag]),
        progress=step("ratings"),
    )
    ratings = np.zeros((len(people), len(labels), 5))
    for batch, reply in zip(batches, replies, strict=True):
        for k, row in zip(batch, parse_ratings(reply, len(batch)), strict=True):
            i, v = cells[k]
            ratings[i, v] = row

    answers = tuple(
        tuple(written[i * len(labels) + v] for v in range(len(labels))) for i in range(len(people))
    )
    found: dict[str, dict[str, list[str]]] = {}
    if themes:
        theme_requests = [
            Request(
                f"themes|{label}",
                themes_system(scenario),
                "\n".join(f"[{p.segment}] {answers[i][v]}" for i, p in enumerate(people)),
            )
            for v, label in enumerate(labels)
        ]
        texts = ask_all(
            model,
            theme_requests,
            store=store,
            workers=workers,
            accept=lambda _, text: parse_themes(text),
            progress=step("themes"),
        )
        found = {label: parse_themes(text) for label, text in zip(labels, texts, strict=True)}
    name = model.name if rater is None else f"{model.name}, rated by {rater.name}"
    return Study(scenario, people, answers, ratings, found, name)
