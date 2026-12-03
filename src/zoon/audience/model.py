"""Send questions to a language model, several at a time, and keep the answers."""

import atexit
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path
from typing import Any, Protocol, cast

ATTEMPTS = 3
DECISIONS_URL = "https://generativelanguage.googleapis.com/v1beta/decisions"
KEY_VARIABLE = "GEMINI_API_KEY"


class Model(Protocol):
    @property
    def name(self) -> str: ...

    def __call__(self, system: str, prompt: str) -> str: ...


class Scorer(Protocol):
    """Rates one text on ordered levels: a probability for each level, lowest first."""

    @property
    def name(self) -> str: ...

    def score(self, text: str, question: str, levels: Sequence[str]) -> list[float]: ...


@dataclass(frozen=True)
class Request:
    """One question. The tag keeps two people with the same description apart."""

    tag: str
    system: str
    prompt: str


@cache
def _empty_directory() -> str:
    path = tempfile.mkdtemp(prefix="zoon-audience-")
    atexit.register(shutil.rmtree, path, ignore_errors=True)
    return path


@dataclass(frozen=True)
class ClaudeCLI:
    """The `claude` command in print mode, with no tools, settings or saved session."""

    name: str = "haiku"
    timeout: float = 180.0

    def command(self, system: str) -> list[str]:
        executable = shutil.which("claude")
        if executable is None:
            raise RuntimeError(
                "The claude command was not found. Install Claude Code and sign in, "
                "or pass another model object to zoon.audience.run."
            )
        return [
            executable,
            "--print",
            "--model",
            self.name,
            "--system-prompt",
            system,
            "--tools",
            "",
            "--strict-mcp-config",
            "--setting-sources",
            "",
            "--no-session-persistence",
            "--disable-slash-commands",
            "--output-format",
            "json",
        ]

    def __call__(self, system: str, prompt: str) -> str:
        done = subprocess.run(
            self.command(system),
            input=prompt,
            capture_output=True,
            text=True,
            timeout=self.timeout,
            cwd=_empty_directory(),
            check=False,
        )
        try:
            reply = cast(dict[str, Any], json.loads(done.stdout))
        except json.JSONDecodeError as error:
            detail = (done.stderr or done.stdout).strip()[:300]
            raise RuntimeError(f"The model command gave no usable reply: {detail}") from error
        if (
            done.returncode != 0
            or reply.get("is_error")
            or not isinstance(reply.get("result"), str)
        ):
            raise RuntimeError(f"The model command failed: {str(reply.get('result'))[:300]}")
        return cast(str, reply["result"]).strip()


@dataclass(frozen=True)
class GeminiDecisions:
    """Google's Decisions API. It returns probabilities over the levels and writes no text."""

    name: str = "gemini-decision-1"
    timeout: float = 60.0
    pause: float = 2.0

    @staticmethod
    def key() -> str:
        key = os.environ.get(KEY_VARIABLE, "").strip()
        if not key:
            raise RuntimeError(f"Set {KEY_VARIABLE} to rate answers with a Gemini decision model.")
        return key

    def score(self, text: str, question: str, levels: Sequence[str]) -> list[float]:
        question_body = {"type": "score", "instructions": question, "criteria": list(levels)}
        body = {"model": self.name, "input": text, "questions": {"rating": question_body}}
        request = urllib.request.Request(
            DECISIONS_URL,
            data=json.dumps(body).encode(),
            headers={"x-goog-api-key": self.key(), "Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                reply = cast(dict[str, Any], json.loads(response.read()))
        except urllib.error.HTTPError as error:
            if error.code == 429 or error.code >= 500:
                time.sleep(self.pause)
            detail = error.read().decode(errors="replace").strip()[:300]
            raise RuntimeError(f"The decisions request failed ({error.code}): {detail}") from error
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as error:
            raise RuntimeError(f"The decisions request failed: {error}") from error
        try:
            found = reply["answers"]["rating"]["probabilities"]
            return [float(found[str(level)]) for level in range(len(levels))]
        except (KeyError, TypeError, ValueError) as error:
            raise RuntimeError("The decisions reply lacks a probability for a level") from error


@dataclass
class Store:
    """Answers kept in a file, one JSON object per line, so a repeated run asks nothing twice."""

    path: Path
    _answers: dict[str, str] = field(default_factory=dict[str, str], init=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, init=False)

    def __post_init__(self) -> None:
        if self.path.exists():
            for line in self.path.read_text().splitlines():
                row = cast(dict[str, str], json.loads(line))
                self._answers[row["key"]] = row["answer"]

    @staticmethod
    def key(model: str, request: Request) -> str:
        text = json.dumps([model, request.tag, request.system, request.prompt])
        return hashlib.sha256(text.encode()).hexdigest()

    def get(self, model: str, request: Request) -> str | None:
        return self._answers.get(self.key(model, request))

    def put(self, model: str, request: Request, answer: str) -> None:
        key = self.key(model, request)
        with self._lock:
            self._answers[key] = answer
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a") as handle:
                row = {"key": key, "tag": request.tag, "prompt": request.prompt, "answer": answer}
                handle.write(json.dumps(row) + "\n")


def ask_all(
    model: Model,
    requests: Sequence[Request],
    *,
    store: Store | None = None,
    workers: int = 6,
    accept: Callable[[Request, str], object] | None = None,
    progress: Callable[[int, int], None] | None = None,
) -> list[str]:
    """Answer every request, in order. `accept` may raise ValueError to ask again."""
    done = 0
    lock = threading.Lock()

    def one(request: Request) -> str:
        nonlocal done
        answer = store.get(model.name, request) if store else None
        failure: Exception | None = None
        for _ in range(ATTEMPTS if answer is None else 0):
            try:
                answer = model(request.system, request.prompt)
                if not answer:
                    raise ValueError("empty answer")
                if accept:
                    accept(request, answer)
                break
            except (RuntimeError, ValueError, subprocess.TimeoutExpired) as error:
                answer, failure = None, error
        if answer is None:
            raise RuntimeError(f"No usable answer for {request.tag}: {failure}")
        if store and store.get(model.name, request) is None:
            store.put(model.name, request, answer)
        with lock:
            done += 1
            if progress:
                progress(done, len(requests))
        return answer

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        return list(pool.map(one, requests))
