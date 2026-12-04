# zoon: agent primer

Simulated individuals and what happens when they interact, with every claim checked or labelled.
`README.md` states what is established and what is exploratory; `docs/design.md` is the design.

This file stands alone. Codex and Antigravity load no primer from the folders above this
repository, so nothing here relies on one. `CLAUDE.md` holds `@AGENTS.md`: edit this file only.

## Before a change

- Run the static job of CI: `uv sync --locked --extra groups`, then `uv run ruff check`, `uv run ruff format --check`, `uv run pyright` and `uv run python -m tests.ci_shards --check`. That last command runs no test.
- CI runs the tests as a second job, in three groups (`steps`, `service`, `remaining`). After `uv sync --locked --extra groups --extra mcp` and `uv run --extra groups python -m zoon.interaction.data`, which downloads the public data set, it runs `uv run --extra groups --extra mcp python -m tests.ci_shards <group>` with `ZOON_REQUIRE_TRAINING=1` set.
- The groups are listed in `tests/ci_shards.py`. A new test file goes into one of them in the same change.
- Branch off `main` before the first edit. A change lands through a pull request on `broomva/zoon`; do not push to `main`.

## What the files here do not say

- The rule of the project: a language model is never asked what a person would do. A person's memory, learning and decision timing are code built from published equations. The audience panel breaks this rule on purpose and is kept apart; do not let its approach into the rest.
- `prereg/h1.md` defines a verdict that has been run as registered, and the held-out groups for the interaction test are sealed. A change to a registration, to held-out data or to scoring changes what a result means: make one only when the ticket asks for exactly that, and say so in the pull request.
- A status in `README.md` (pass, draft, exploratory, unvalidated) is a claim with evidence behind it. Change one only together with the evidence.
- Some commands call a paid model API with a key from the environment. Never put a key in a file, a test or a log.

## Boundaries

- This repository is public. Keep credentials, client or personal data, and text from a private repository out of its files, commit messages and pull requests.
- Owner: Broomva. Work is tracked as a ticket in the Broomva team in Linear; name the ticket in the branch and in the pull request.
