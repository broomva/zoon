"""Command-line access to the simulation lab."""

import argparse
import json
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

from zoon.lab import Scenario, ask, compare, simulate, sweep
from zoon.lab.experiments import FIELDS
from zoon.lab.questions import QUESTIONS
from zoon.lab.report import Report, experiment_report, html
from zoon.lab.simulation import SCOPE, check


def _output_options(command: argparse.ArgumentParser) -> None:
    command.add_argument("--json", action="store_true", help="print JSON")
    command.add_argument("--html", type=Path, metavar="FILE", help="write a standalone report")


def _run_options(command: argparse.ArgumentParser) -> None:
    command.add_argument("--groups", type=int)
    command.add_argument("--seed", type=int)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, epilog=SCOPE)
    commands = parser.add_subparsers(dest="command", required=True)
    games = commands.add_parser("games", help="list preset games")
    run = commands.add_parser("run", help="simulate from a JSON file or flags")
    run.add_argument("scenario", type=Path, nargs="?")
    run.add_argument("--game", help="preset name")
    run.add_argument("--seat", metavar="N=KIND", action="append", default=[])
    run.add_argument("--no-observe", action="store_true")
    _run_options(run)
    comp = commands.add_parser("compare", help="compare two JSON scenarios")
    comp.add_argument("a", type=Path)
    comp.add_argument("b", type=Path)
    comp.add_argument("--seats", type=int, nargs="+", help="one-based seat numbers")
    comp.add_argument("--resamples", type=int, default=2000)
    comp.add_argument("--seed", type=int, default=Scenario.seed, help="bootstrap seed")
    varied = commands.add_parser("sweep", help="vary one field of a JSON scenario")
    varied.add_argument("scenario", type=Path)
    varied.add_argument("field", choices=FIELDS)
    varied.add_argument("values", nargs="+", help="values as JSON, or bare strings")
    question = commands.add_parser("ask", help="run a built-in question")
    question.add_argument("name", choices=QUESTIONS)
    _run_options(question)
    training = commands.add_parser("check", help="compare a preset with local training groups")
    training.add_argument("game")
    _run_options(training)
    for command in (games, run, comp, varied, question, training):
        _output_options(command)
    return parser


def _read(path: Path) -> Scenario:
    return Scenario.from_json(path.read_text(encoding="utf-8"))


def _from_flags(args: argparse.Namespace) -> Scenario:
    base = _read(args.scenario) if args.scenario is not None else Scenario()
    if args.game is not None and args.scenario is not None:
        raise ValueError("Choose a scenario file or --game.")
    scenario = replace(
        base,
        game=args.game or base.game,
        groups=base.groups if args.groups is None else args.groups,
        seed=base.seed if args.seed is None else args.seed,
        observe=base.observe and not args.no_observe,
    )
    if not args.seat:
        return scenario
    size = scenario.rules().size
    kinds = list(scenario.seats or ("zoon",) * size)
    for option in args.seat:
        number, equals, kind = option.partition("=")
        if not equals or not number.isdecimal() or not 1 <= int(number) <= size:
            raise ValueError(f"Use --seat N=KIND with N from 1 to {size}.")
        kinds[int(number) - 1] = kind
    return replace(scenario, seats=tuple(kinds))


def _value(raw: str) -> object:
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return raw


def _report(args: argparse.Namespace) -> Report:
    match args.command:
        case "games":
            return Report("Preset games", games=True)
        case "run":
            scenario = _from_flags(args)
            return Report(scenario.label, (simulate(scenario),))
        case "compare":
            result = compare(
                _read(args.a),
                _read(args.b),
                seats=args.seats,
                resamples=args.resamples,
                seed=args.seed,
            )
            return experiment_report("Scenario comparison", result)
        case "sweep":
            return experiment_report(
                f"Varying {args.field}",
                sweep(_read(args.scenario), args.field, [_value(v) for v in args.values]),
                args.field,
            )
        case "ask" | "check":
            groups = Scenario.groups if args.groups is None else args.groups
            seed = Scenario.seed if args.seed is None else args.seed
            if args.command == "ask":
                return experiment_report(QUESTIONS[args.name], ask(args.name, groups, seed))
            return Report(
                f"Training check for {args.game}", check(args.game, groups, seed), show_rounds=True
            )
        case _:
            raise ValueError("Unknown command.")


def main(argv: Sequence[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        report = _report(args)
        if args.html:
            args.html.write_text(html(report), encoding="utf-8")
        print(
            json.dumps(report.payload(), indent=2, allow_nan=False) if args.json else report.text()
        )
    except (ValueError, OSError) as error:
        parser.exit(2, f"{parser.prog}: {error}\n{SCOPE}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
