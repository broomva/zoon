"""Every run command in the operator notes is accepted by its CLI."""

import re
import shlex
from pathlib import Path
from typing import NoReturn
from unittest.mock import Mock

import pytest

from tests.interaction_run_support import git
from zoon.interaction import run
from zoon.interaction.report import RESULT_PATH

NOTES = Path(__file__).resolve().parents[1] / "docs" / "interaction" / "running.md"


class Dispatched(BaseException):
    """Stop after parsing, before any guarded work."""


def test_running_notes_show_accepted_commands(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stages: list[tuple[str, str | None, str | None]] = []

    def execute(step: str, *, repair: str | None, end_chat: str | None = None) -> NoReturn:
        stages.append((step, repair, end_chat))
        raise Dispatched

    monkeypatch.setattr(run, "Run", Mock(return_value=Mock(execute=execute)))
    git(tmp_path, "init", "-q")
    result = tmp_path / RESULT_PATH
    result.parent.mkdir(parents=True)
    (tmp_path / ".gitignore").write_text(f"/{RESULT_PATH}\n")
    result.write_text("Synthetic result\n")

    commands = [
        shlex.split(line)
        for block in re.findall(r"\n```sh\n(.*?)\n```", NOTES.read_text(), flags=re.S)
        for line in block.splitlines()
    ]
    git_commands: list[list[str]] = []
    for words in commands:
        if words[0] == "git":
            git_commands.append(words)
            git(tmp_path, *words[1:])
        else:
            assert words[:3] == ["python", "-m", "zoon.interaction.run"]
            with pytest.raises(Dispatched):
                run.main(words[3:])
    assert git_commands == [["git", "add", "-f", RESULT_PATH]]
    assert git(tmp_path, "diff", "--cached", "--name-only").strip() == RESULT_PATH
    assert tuple(step for step, _, _ in stages[:5]) == run.ORDER
    assert stages == [
        ("calibrate", None, None),
        ("closed-loop", None, None),
        ("recall", None, None),
        ("held-out", None, None),
        ("report", None, None),
        ("held-out", None, None),
        ("report", None, None),
        ("held-out", "REASON", None),
        ("report", "REASON", None),
        ("closed-loop", None, "REASON"),
        ("recall", None, "REASON"),
    ]
