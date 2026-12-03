"""Describe what is shown, to whom, and what is asked."""

import json
from dataclasses import dataclass, field
from typing import Any, cast

import numpy as np

Labels = tuple[str, str, str, str, str]

# A default question and the five points of its scale, lowest first.
SCALES: dict[str, tuple[str, Labels]] = {
    "purchase": (
        "How likely are you to buy this?",
        (
            "definitely would not buy it",
            "probably would not buy it",
            "not sure",
            "probably would buy it",
            "definitely would buy it",
        ),
    ),
    "try": (
        "How likely are you to try this?",
        (
            "definitely would not try it",
            "probably would not try it",
            "not sure",
            "probably would try it",
            "definitely would try it",
        ),
    ),
    "support": (
        "What do you think of this?",
        (
            "strongly against it",
            "somewhat against it",
            "neutral or indifferent",
            "somewhat in favour of it",
            "strongly in favour of it",
        ),
    ),
    "share": (
        "Would you pass this on to other people?",
        (
            "definitely would not pass it on",
            "probably would not pass it on",
            "not sure",
            "probably would pass it on",
            "definitely would pass it on",
        ),
    ),
}

# Shares of the five adopter categories in Rogers, Diffusion of Innovations.
OUTLOOKS: tuple[tuple[float, str], ...] = (
    (0.025, "is among the first to try anything new"),
    (0.135, "picks up new things early, once they look promising"),
    (0.34, "takes up new things after seeing others use them"),
    (0.34, "is sceptical of new things and waits until most people have switched"),
    (0.16, "sticks with what they know and changes only when they have to"),
)
BUDGETS = ("watches every expense", "spends carefully", "spends freely on things they value")
PEOPLE = (4, 500)
VARIANTS = 6


@dataclass(frozen=True)
class Segment:
    name: str
    who: str
    share: float = 1.0
    ages: tuple[int, int] = (22, 65)


@dataclass(frozen=True)
class Person:
    number: int
    segment: str
    description: str


@dataclass(frozen=True)
class Scenario:
    name: str
    variants: dict[str, str]
    audience: tuple[Segment, ...]
    scale: str | Labels = "support"
    question: str = ""
    setting: str = ""
    people: int = 40
    seed: int = 1
    traits: dict[str, tuple[str, ...]] = field(default_factory=dict[str, tuple[str, ...]])

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("Give the scenario a name.")
        if not 1 <= len(self.variants) <= VARIANTS:
            raise ValueError(f"Provide between one and {VARIANTS} variants.")
        if any(not k.strip() or not v.strip() for k, v in self.variants.items()):
            raise ValueError("Every variant needs a label and a text.")
        if not self.audience:
            raise ValueError("Describe at least one audience segment.")
        names = [segment.name for segment in self.audience]
        if len(set(names)) != len(names) or any(not name.strip() for name in names):
            raise ValueError("Segment names must be distinct and not empty.")
        for segment in self.audience:
            low, high = segment.ages
            if not segment.who.strip() or not segment.share > 0 or not 0 < low <= high:
                raise ValueError(
                    f"Segment {segment.name!r} needs a description, a positive share "
                    "and an age range."
                )
        if isinstance(self.scale, str) and self.scale not in SCALES:
            raise ValueError(f"Unknown scale {self.scale!r}. Use one of {', '.join(SCALES)}.")
        if not isinstance(self.scale, str) and not self.question.strip():
            raise ValueError("A custom scale needs a question.")
        if not PEOPLE[0] <= self.people <= PEOPLE[1]:
            raise ValueError(f"People must be between {PEOPLE[0]} and {PEOPLE[1]}.")
        if self.seed < 0:
            raise ValueError("Seed must not be negative.")
        if any(not options for options in self.traits.values()):
            raise ValueError("Every trait needs at least one option.")

    @property
    def labels(self) -> Labels:
        return SCALES[self.scale][1] if isinstance(self.scale, str) else self.scale

    @property
    def asked(self) -> str:
        if self.question.strip() or not isinstance(self.scale, str):
            return self.question.strip()
        return SCALES[self.scale][0]

    def counts(self) -> tuple[int, ...]:
        """Split the panel across segments by largest remainder."""
        total = sum(segment.share for segment in self.audience)
        exact = [self.people * segment.share / total for segment in self.audience]
        counts = [int(value) for value in exact]
        order = sorted(range(len(exact)), key=lambda i: (counts[i] - exact[i], i))
        for i in order[: self.people - sum(counts)]:
            counts[i] += 1
        return tuple(counts)

    def panel(self) -> tuple[Person, ...]:
        """Draw the people: the same scenario and seed give the same panel."""
        rng = np.random.default_rng(self.seed)
        weights = np.array([share for share, _ in OUTLOOKS])
        with_budget = self.scale == "purchase" and "budget" not in self.traits
        people: list[Person] = []
        for segment, count in zip(self.audience, self.counts(), strict=True):
            for _ in range(count):
                age = int(rng.integers(segment.ages[0], segment.ages[1] + 1))
                outlook = OUTLOOKS[int(rng.choice(len(OUTLOOKS), p=weights / weights.sum()))][1]
                parts = [segment.who.strip().rstrip("."), f"Age {age}"]
                parts.append(f"With new things, this person {outlook}")
                if with_budget:
                    parts.append(f"With money, this person {BUDGETS[int(rng.integers(3))]}")
                for trait, options in self.traits.items():
                    parts.append(f"{trait}: {options[int(rng.integers(len(options)))]}")
                people.append(Person(len(people) + 1, segment.name, ". ".join(parts) + "."))
        return tuple(people)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "setting": self.setting,
            "question": self.asked,
            "scale": self.scale if isinstance(self.scale, str) else list(self.scale),
            "variants": dict(self.variants),
            "audience": [
                {"name": s.name, "who": s.who, "share": s.share, "ages": list(s.ages)}
                for s in self.audience
            ],
            "traits": {name: list(options) for name, options in self.traits.items()},
            "people": self.people,
            "seed": self.seed,
        }

    @classmethod
    def from_dict(cls, raw: object) -> "Scenario":
        if not isinstance(raw, dict):
            raise ValueError("A scenario must be a JSON object.")
        data = cast(dict[str, Any], raw)
        unknown = set(data) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(f"Unknown scenario fields: {', '.join(sorted(unknown))}.")
        try:
            audience = tuple(
                Segment(
                    name=str(s["name"]),
                    who=str(s["who"]),
                    share=float(s.get("share", 1.0)),
                    ages=(int(s["ages"][0]), int(s["ages"][1])) if "ages" in s else (22, 65),
                )
                for s in cast(list[dict[str, Any]], data["audience"])
            )
            scale = data.get("scale", "support")
            if not isinstance(scale, str):
                labels = tuple(str(label) for label in cast(list[Any], scale))
                if len(labels) != 5:
                    raise ValueError("A custom scale needs exactly five labels, lowest first.")
                scale = labels
            traits = cast(dict[str, list[Any]], data.get("traits", {}))
            return cls(
                name=str(data["name"]),
                variants={str(k): str(v) for k, v in dict(data["variants"]).items()},
                audience=audience,
                scale=scale,
                question=str(data.get("question", "")),
                setting=str(data.get("setting", "")),
                people=int(data.get("people", 40)),
                seed=int(data.get("seed", 1)),
                traits={str(k): tuple(str(o) for o in v) for k, v in traits.items()},
            )
        except (KeyError, TypeError, IndexError, AttributeError) as error:
            raise ValueError(f"The scenario is missing or misuses a field: {error}.") from error

    @classmethod
    def from_json(cls, text: str) -> "Scenario":
        try:
            return cls.from_dict(json.loads(text))
        except json.JSONDecodeError as error:
            raise ValueError(f"The scenario is not valid JSON: {error}.") from error


EXAMPLE = Scenario(
    name="Meeting notes, paid tier",
    setting="You see this announcement in the app you already use for notes.",
    scale="purchase",
    question="How likely are you to subscribe?",
    variants={
        "12 a month": (
            "New: Notes Plus. It records your meetings, writes the summary and the list "
            "of things to do, and files them with your notes. 12 dollars a month."
        ),
        "8 a month, paid yearly": (
            "New: Notes Plus. It records your meetings, writes the summary and the list "
            "of things to do, and files them with your notes. 96 dollars a year, "
            "which is 8 dollars a month."
        ),
    },
    audience=(
        Segment("Freelancers", "A freelance designer or writer who pays for their own tools", 0.4),
        Segment("Managers", "A team manager at a mid-sized company with many meetings", 0.35),
        Segment("Students", "A university student who uses the free plan", 0.25, (18, 26)),
    ),
    people=40,
)
