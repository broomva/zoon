"""Turn a study summary into plain text or one self-contained HTML page."""

from html import escape
from typing import Any

LIMITS = (
    "These are a language model's written reactions in the voice of described people, "
    "rated by the same model without knowing which variant each answer followed. They are "
    "not measurements of real people. Published evidence for write-then-rate methods covers "
    "stated purchase intent for consumer products: it reproduced the order of products "
    "better than their levels, and some differences between groups not at all. The "
    "intervals show variation between the simulated people only. Use the order of the "
    "variants and the reasons people gave; do not read a level as a forecast."
)
THEMES = (
    ("for", "In favour"),
    ("against", "Against or indifferent"),
    ("notable", "One group only"),
)


def _signed(value: float) -> str:
    return f"{value:+.2f}"


def text(summary: dict[str, Any]) -> str:
    scenario = summary["scenario"]
    variants: dict[str, Any] = summary["variants"]
    width = max(len(label) for label in variants) + 2
    lines = [
        scenario["name"],
        f"Asked of {summary['people']} simulated people: {scenario['question']}",
        f"Scale: 1 = {summary['labels'][0]}, 5 = {summary['labels'][4]}. "
        f"Model: {summary['model']}.",
        "",
        f"{'Variant':<{width}}{'Mean':>6}  {'95% interval':<14}{'Top two':>8}{'Bottom two':>12}",
    ]
    for label, row in variants.items():
        interval = f"{row['low']:.2f} to {row['high']:.2f}"
        lines.append(
            f"{label:<{width}}{row['mean']:>6.2f}  {interval:<14}"
            f"{row['favourable']:>8.0%}{row['unfavourable']:>12.0%}"
        )
    for label, row in summary["differences"].items():
        lines += [
            "",
            f"{label} minus {row['against']}: {_signed(row['difference'])} "
            f"(95% interval {_signed(row['low'])} to {_signed(row['high'])})",
        ]
    lines += ["", "Mean by kind of person"]
    for name, row in summary["segments"].items():
        means = ", ".join(f"{label} {mean:.2f}" for label, mean in row["means"].items() if mean)
        lines.append(f"  {name} ({row['people']}): {means}")
    for label, themes in summary["themes"].items():
        lines += ["", f"What people said about: {label}"]
        for key, title in THEMES:
            lines += [f"  {title}: {item}" for item in themes.get(key, [])]
    for label, quotes in summary["quotes"].items():
        lines += ["", f"Highest, middle and lowest answers to: {label}"]
        for quote in quotes:
            lines.append(f"  [{quote['segment']}, {quote['rating']:.1f}] {quote['answer']}")
    lines += ["", LIMITS]
    return "\n".join(lines)


def _bar(label: str, row: dict[str, Any], labels: list[str]) -> str:
    """One stacked bar: the share of the panel's ratings at each scale point."""
    width, height, gap, x = 640.0, 26.0, 2.0, 0.0
    parts: list[str] = []
    for point, share in enumerate(row["shares"], 1):
        span = max(share * width - gap, 0.0)
        tip = f"{label}: {share:.0%} at {point} ({labels[point - 1]})"
        parts.append(
            f'<rect class="p{point}" x="{x:.1f}" y="0" width="{span:.1f}" height="{height}" '
            f'rx="3"><title>{escape(tip)}</title></rect>'
        )
        if span >= 34:
            parts.append(
                f'<text class="p{point}" x="{x + span / 2:.1f}" y="17" text-anchor="middle">'
                f"{share:.0%}</text>"
            )
        x += share * width
    name = escape(f"Ratings of {label}")
    return (
        f'<svg viewBox="0 0 {width:.0f} {height:.0f}" role="img" aria-label="{name}">'
        + "".join(parts)
        + "</svg>"
    )


def html(summary: dict[str, Any]) -> str:
    scenario = summary["scenario"]
    labels: list[str] = summary["labels"]
    variants: dict[str, Any] = summary["variants"]
    legend = "".join(
        f'<li><span class="swatch p{point}"></span>{point} · {escape(label)}</li>'
        for point, label in enumerate(labels, 1)
    )
    bars = "".join(
        f'<div class="variant"><p><b>{escape(label)}</b><span>mean {row["mean"]:.2f} '
        f"(95% interval {row['low']:.2f} to {row['high']:.2f})</span></p>"
        f"{_bar(label, row, labels)}</div>"
        for label, row in variants.items()
    )
    differences = "".join(
        f"<p><b>{escape(label)}</b> minus <b>{escape(row['against'])}</b>: "
        f"{_signed(row['difference'])} points "
        f"(95% interval {_signed(row['low'])} to {_signed(row['high'])}).</p>"
        for label, row in summary["differences"].items()
    )
    head = "".join(f'<th class="n">{escape(label)}</th>' for label in variants)
    segments = "".join(
        f"<tr><th>{escape(name)}</th><td class='n'>{row['people']}</td>"
        + "".join(
            f'<td class="n">{mean:.2f}</td>' if mean else '<td class="n">none</td>'
            for mean in row["means"].values()
        )
        + "</tr>"
        for name, row in summary["segments"].items()
    )
    said = ""
    for label in variants:
        themes = summary["themes"].get(label, {})
        columns = "".join(
            f"<div><h4>{title}</h4><ul>"
            + "".join(f"<li>{escape(item)}</li>" for item in themes.get(key, []))
            + "</ul></div>"
            for key, title in THEMES
            if themes.get(key)
        )
        quotes = "".join(
            f"<blockquote>{escape(quote['answer'])}"
            f"<footer>{escape(quote['segment'])}, rated {quote['rating']:.1f}</footer></blockquote>"
            for quote in summary["quotes"][label]
        )
        said += (
            f"<section><h3>{escape(label)}</h3>"
            f'<p class="shown">{escape(scenario["variants"][label])}</p>'
            f'<div class="themes">{columns}</div>{quotes}</section>'
        )
    title = escape(scenario["name"])
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title>
<style>
:root {{ color-scheme: light dark; font-family: system-ui, sans-serif; line-height: 1.45;
  --surface: #ffffff; --text: #191919; --muted: #666666; --rule: #dddddd;
  --p1: #ec4647; --p2: #f5a3a4; --p3: #dcdcdc; --p4: #84b9f3; --p5: #257de0; }}
@media (prefers-color-scheme: dark) {{ :root {{
  --surface: #191919; --text: #efefef; --muted: #9c9c9c; --rule: #383838;
  --p1: #eb6263; --p2: #8f4a4b; --p3: #4a4a4a; --p4: #1757ac; --p5: #338ced; }} }}
body {{ max-width: 980px; margin: 1rem auto; padding: 0 0.5rem; }}
h1 {{ margin-bottom: 0.2rem; }} h2 {{ margin-top: 2.2rem; }} .muted {{ color: var(--muted); }}
table {{ border-collapse: collapse; width: 100%; }}
th, td {{ text-align: left; padding: 0.45rem 0.6rem; border-bottom: 1px solid var(--rule);
  vertical-align: middle; }}
th {{ font-weight: 600; }} .n {{ text-align: right; white-space: nowrap; }}
.variant p {{ display: flex; justify-content: space-between; gap: 1rem; margin: 1rem 0 0.3rem; }}
.variant span {{ color: var(--muted); }} .variant svg {{ display: block; width: 100%; }}
svg text {{ font-size: 12px; fill: #191919; }} svg text.p1, svg text.p5 {{ fill: #ffffff; }}
rect.p1, .swatch.p1 {{ fill: var(--p1); background: var(--p1); }}
rect.p2, .swatch.p2 {{ fill: var(--p2); background: var(--p2); }}
rect.p3, .swatch.p3 {{ fill: var(--p3); background: var(--p3); }}
rect.p4, .swatch.p4 {{ fill: var(--p4); background: var(--p4); }}
rect.p5, .swatch.p5 {{ fill: var(--p5); background: var(--p5); }}
@media (prefers-color-scheme: dark) {{ svg text.p2, svg text.p3, svg text.p4 {{ fill: #efefef; }} }}
.legend {{ list-style: none; padding: 0; display: flex; flex-wrap: wrap; gap: 0.3rem 1.2rem;
  color: var(--muted); font-size: 0.9rem; }}
.swatch {{ display: inline-block; width: 0.8rem; height: 0.8rem; border-radius: 3px;
  margin-right: 0.4rem; vertical-align: -1px; }}
.themes {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(230px, 1fr));
  gap: 0 1.5rem; }}
h4 {{ margin: 0.8rem 0 0.2rem; }} ul {{ margin-top: 0.2rem; padding-left: 1.1rem; }}
.shown {{ border-left: 3px solid var(--rule); padding-left: 0.8rem; color: var(--muted); }}
blockquote {{ margin: 0.8rem 0; padding: 0.6rem 0.9rem; border: 1px solid var(--rule);
  border-radius: 8px; }}
blockquote footer {{ color: var(--muted); font-size: 0.85rem; margin-top: 0.3rem; }}
.limits {{ border-top: 1px solid var(--rule); margin-top: 2.5rem; padding-top: 1rem;
  color: var(--muted); font-size: 0.9rem; }}
</style></head><body>
<h1>{title}</h1>
<p class="muted">{summary["people"]} simulated people were asked:
<b>{escape(scenario["question"])}</b> {escape(scenario["setting"])}</p>
<h2>How each variant was rated</h2>
<ul class="legend">{legend}</ul>
{bars}
{differences}
<h2>By kind of person</h2>
<table><thead><tr><th>Kind</th><th class="n">People</th>{head}</tr></thead>
<tbody>{segments}</tbody></table>
<h2>What people said</h2>
{said}
<p class="limits">{escape(LIMITS)} Model: {escape(summary["model"])}.</p>
</body></html>
"""
