"""Show an announcement or product to described people and read their reactions.

Unlike the rest of zoon, this part does ask a language model what a person would say.
"""

from zoon.audience.model import ClaudeCLI, Model, Request, Store, ask_all
from zoon.audience.report import LIMITS, html, text
from zoon.audience.scenario import EXAMPLE, SCALES, Person, Scenario, Segment
from zoon.audience.study import Study, run

__all__ = [
    "EXAMPLE",
    "LIMITS",
    "SCALES",
    "ClaudeCLI",
    "Model",
    "Person",
    "Request",
    "Scenario",
    "Segment",
    "Store",
    "Study",
    "ask_all",
    "html",
    "run",
    "text",
]
