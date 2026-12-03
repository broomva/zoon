"""Command line: `python -m zoon.audience example` and `run FILE`."""

import argparse
import json
import sys
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

from zoon import audience


def main(
    arguments: Sequence[str] | None = None,
    model: audience.Model | None = None,
    rater: audience.Scorer | None = None,
) -> None:
    parser = argparse.ArgumentParser(
        prog="zoon-audience",
        description="Show variants of a text to simulated people and compare their reactions.",
        epilog=audience.LIMITS,
    )
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("example", help="print an example scenario to edit")
    run = commands.add_parser("run", help="run a scenario file")
    run.add_argument("scenario", type=Path, help="scenario JSON file")
    run.add_argument("--out", type=Path, help="directory for answers, result and report")
    run.add_argument("--model", default="haiku", help="model name for the claude command")
    run.add_argument(
        "--rater",
        help="rate the answers with a Gemini decision model, such as gemini-decision-1, "
        f"instead of the model that wrote them (needs {audience.KEY_VARIABLE})",
    )
    run.add_argument("--people", type=int, help="override the number of people")
    run.add_argument("--workers", type=int, default=6, help="questions sent at the same time")
    run.add_argument("--no-themes", action="store_true", help="skip the summary of reasons")
    run.add_argument("--json", action="store_true", help="print the result as JSON")
    options = parser.parse_args(arguments)

    if options.command == "example":
        print(json.dumps(audience.EXAMPLE.to_dict(), indent=2))
        return
    try:
        scenario = audience.Scenario.from_json(options.scenario.read_text())
        if options.people is not None:
            scenario = replace(scenario, people=options.people)
    except (OSError, ValueError) as error:
        raise SystemExit(f"Cannot use {options.scenario}: {error}") from error
    out: Path = options.out or options.scenario.with_suffix("")
    out.mkdir(parents=True, exist_ok=True)

    def progress(step: str, done: int, total: int) -> None:
        print(f"\r{step}: {done} of {total}   ", end="", file=sys.stderr, flush=True)
        if done == total:
            print(file=sys.stderr)

    try:
        if rater is None and options.rater:
            audience.GeminiDecisions.key()
            rater = audience.GeminiDecisions(options.rater)
        study = audience.run(
            scenario,
            model or audience.ClaudeCLI(options.model),
            store=audience.Store(out / "answers.jsonl"),
            rater=rater,
            workers=options.workers,
            themes=not options.no_themes,
            progress=progress,
        )
    except RuntimeError as error:
        raise SystemExit(str(error)) from error
    summary = study.summary()
    (out / "result.json").write_text(
        json.dumps({"summary": summary, "records": study.records()}, indent=2)
    )
    (out / "report.html").write_text(audience.html(summary))
    print(json.dumps(summary, indent=2) if options.json else audience.text(summary))
    print(f"\nReport: {out / 'report.html'}", file=sys.stderr)


if __name__ == "__main__":
    main()
