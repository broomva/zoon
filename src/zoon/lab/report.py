"""Render the same simulation results for people and tools."""

from dataclasses import asdict, dataclass
from html import escape
from typing import Any

from zoon.interaction.games import GAMES, ROUNDS
from zoon.lab.experiments import Comparison, SweepRow
from zoon.lab.simulation import MEASURES, SCOPE, Result


def list_games() -> list[dict[str, Any]]:
    return [
        {
            "game": game.cell,
            "endowments": list(game.endowments),
            "productivities": list(map(float, game.productivities)),
        }
        for game in sorted(GAMES.values(), key=lambda game: game.cell)
    ]


@dataclass(frozen=True)
class Report:
    title: str
    results: tuple[Result, ...] = ()
    comparison: Comparison | None = None
    sweep_rows: tuple[SweepRow, ...] = ()
    field: str | None = None
    games: bool = False
    show_rounds: bool = False

    def labels(self) -> tuple[str, ...]:
        if self.sweep_rows:
            return tuple(f"{self.field} = {row.value}" for row in self.sweep_rows)
        if self.comparison:
            return tuple(
                f"{side} · {r.scenario.label}"
                for side, r in zip(("A", "B"), self.results, strict=True)
            )
        return tuple(r.scenario.label for r in self.results)

    def sentences(self) -> list[str]:
        if self.comparison is None:
            return []
        c = self.comparison
        seats = ", ".join(map(str, c.seats)) if c.seats else "all"
        method = "paired" if c.paired else "independent"
        return [
            f"Seats measured: {seats}. {c.resamples:,} {method} group resamples, seed {c.seed}.",
            *[
                diff.sentence if diff else f"{name.capitalize()} is undefined in this comparison."
                for name, diff in c.differences.items()
            ],
        ]

    def notes(self) -> list[str]:
        if any(r.scenario.game is None for r in self.results):
            return ["Custom rules use the fitted response outside its preset games."]
        return []

    def payload(self) -> dict[str, Any]:
        payload: dict[str, Any] = {"title": self.title}
        if self.games:
            payload["games"] = list_games()
        elif self.comparison:
            payload["comparison"] = asdict(self.comparison)
        elif self.sweep_rows:
            payload.update(field=self.field, rows=[asdict(row) for row in self.sweep_rows])
        elif len(self.results) == 1:
            payload["result"] = asdict(self.results[0])
        else:
            payload["results"] = [asdict(result) for result in self.results]
        if notes := self.notes():
            payload["notes"] = notes
        return {**payload, "scope": SCOPE}

    def summary_rows(self) -> list[tuple[str, ...]]:
        rows: list[tuple[str, ...]] = []
        for label, result in zip(self.labels(), self.results, strict=True):
            means = tuple(
                f"{metric.mean:.3f}" if (metric := result.summaries[name]) else "—"
                for name in MEASURES
            )
            rows.append((label, str(result.group_count), *means))
        return rows

    def text(self) -> str:
        lines = [self.title]
        if self.games:
            for game in list_games():
                lines.append(
                    f"{game['game']}  endowments {game['endowments']}  "
                    f"productivities {game['productivities']}"
                )
        else:
            header = ("Scenario", "Groups", *MEASURES)
            rows = [header, *self.summary_rows()]
            widths = [max(map(len, column)) for column in zip(*rows, strict=True)]
            lines.extend(
                "  ".join(
                    word.ljust(width) for word, width in zip(row, widths, strict=True)
                ).rstrip()
                for row in rows
            )
            lines.extend(self.sentences())
            lines.extend(self.notes())
            if self.show_rounds:
                lines.append("Round  " + "  ".join(self.labels()))
                for n in range(ROUNDS):
                    lines.append(
                        f"{n + 1:>5}  "
                        + "  ".join(f"{r.share_by_round[n]:.3f}" for r in self.results)
                    )
        return "\n".join([*lines, SCOPE])


def experiment_report(
    title: str, experiment: Comparison | tuple[SweepRow, ...], field: str = "seats"
) -> Report:
    if isinstance(experiment, Comparison):
        return Report(title, (experiment.a, experiment.b), comparison=experiment)
    return Report(
        title, tuple(row.result for row in experiment), sweep_rows=experiment, field=field
    )


def _table(headers: tuple[str, ...], rows: list[tuple[str, ...]]) -> str:
    head = "".join(f'<th scope="col">{escape(value)}</th>' for value in headers)
    body = "".join("<tr>" + "".join(f"<td>{escape(v)}</td>" for v in row) + "</tr>" for row in rows)
    return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


def _chart(report: Report) -> str:
    colors = ("#3976d4", "#c65a21", "#16825d", "#a94f9d", "#987200")
    paths: list[str] = []
    legend: list[str] = []
    grid = "".join(
        f'<path d="M 48 {y} H 680"/><text x="7" y="{y + 4}">{v}</text>'
        for y, v in ((16, "100%"), (106, "50%"), (196, "0%"))
    )
    for i, (label, result) in enumerate(zip(report.labels(), report.results, strict=True)):
        color = colors[i % len(colors)]
        points = " ".join(
            f"{48 + n * 632 / (ROUNDS - 1):.2f},{196 - share * 180:.2f}"
            for n, share in enumerate(result.share_by_round)
        )
        paths.append(
            f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="2.5">'
            f"<title>{escape(label)}</title></polyline>"
        )
        legend.append(f'<li style="border-color:{color}">{escape(label)}</li>')
    return (
        '<svg viewBox="0 0 700 234" role="img" aria-label="Mean contribution share by round">'
        f'<g class="grid">{grid}</g>{"".join(paths)}'
        '<text x="48" y="220">1</text><text x="344" y="220">Round</text>'
        '<text x="665" y="220">20</text></svg>'
        f'<ul class="legend">{"".join(legend)}</ul>'
    )


def html(report: Report) -> str:
    title = escape(report.title)
    body: list[str] = []
    if report.games:
        body.append(
            _table(
                ("Game", "Endowments", "Productivities"),
                [(g["game"], str(g["endowments"]), str(g["productivities"])) for g in list_games()],
            )
        )
    else:
        body.extend(
            [
                "<h2>Mean contribution share by round</h2>",
                _chart(report),
                "<h2>Means across groups</h2>",
                _table(("Scenario", "Groups", *MEASURES), report.summary_rows()),
            ]
        )
        body.extend(
            f"<p>{escape(sentence)}</p>" for sentence in [*report.sentences(), *report.notes()]
        )
        if report.show_rounds:
            body.append(
                _table(
                    ("Round", *report.labels()),
                    [
                        (str(n + 1), *(f"{r.share_by_round[n]:.3f}" for r in report.results))
                        for n in range(ROUNDS)
                    ],
                )
            )
        for label, result in zip(report.labels(), report.results, strict=True):
            rows = [
                (name, *(f"{v:.3f}" for v in (s.mean, s.p10, s.p50, s.p90)))
                if s
                else (name, "—", "—", "—", "—")
                for name, s in result.summaries.items()
            ]
            body.extend(
                [
                    f"<h2>{escape(label)}</h2>",
                    _table(("Measure", "Mean", "P10", "P50", "P90"), rows),
                    f"<details><summary>Scenario JSON</summary>"
                    f"<pre>{escape(result.scenario.to_json())}</pre></details>",
                ]
            )
    return f"""<!doctype html>
<html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title>
<style>
:root {{ color-scheme: light dark; font-family: system-ui, sans-serif; }}
body {{ max-width: 800px; margin: 2rem auto; padding: 0 1rem; line-height: 1.55; }}
table {{ display: block; overflow-x: auto; border-collapse: collapse; margin-bottom: 1rem; }}
th, td {{ padding: .4rem .65rem; text-align: left; border-bottom: 1px solid GrayText; }}
svg {{ display: block; width: 100%; }} svg text {{ fill: currentColor; font-size: 13px; }}
.grid path {{ stroke: GrayText; opacity: .4; }}
.legend {{ list-style: none; display: flex; flex-wrap: wrap; gap: .6rem 1.2rem; padding: 0; }}
.legend li {{ border-left: .3rem solid; padding-left: .4rem; overflow-wrap: anywhere; }}
pre {{ overflow: auto; padding: 1rem; background: Field; }}
footer {{ margin-top: 2rem; border-top: 1px solid GrayText; padding-top: 1rem; }}
</style>
<main><h1>{title}</h1>{"".join(body)}</main>
<footer>{escape(SCOPE)}</footer></html>
"""
