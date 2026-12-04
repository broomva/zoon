# zoon: agent primer

Simulated individuals and what happens when they interact.
`README.md` states what is established and what is exploratory; `docs/design.md` is the design.

This file stands alone. Codex and Antigravity load no primer from the folders above this
repository, so nothing here relies on one. `CLAUDE.md` holds `@AGENTS.md`: edit this file only.

## Before a change

- CI is `.github/workflows/ci.yml`, in two jobs: run the steps of both before a commit. This primer does not repeat them.
- CI does not check every rule. `docs/design.md` (the conditions before the first public commit, and open questions 6 and 7) forbids committing a transcript before the provider's terms are read, or a dataset without an explicit licence.
- The test files are split into groups in `tests/ci_shards.py`. A new test file goes into one of them in the same change.
- Branch off `main` before the first edit. A change lands through a pull request on `broomva/zoon`; do not push to `main`.

## What the files here do not say

- The rule of the project: a language model is never asked what a person would do. A person's memory, learning and decision timing are code built from published equations. The audience panel breaks this rule on purpose and is kept apart; do not let its approach into the rest.
- `prereg/h1.md` defines a verdict that has been run as registered, and the held-out groups for the interaction test are sealed. A change to a registration, to held-out data or to scoring changes what a result means: make one only when the ticket asks for exactly that, and say so in the pull request.
- A status in `README.md` (pass, draft, exploratory, unvalidated) is a claim with evidence behind it. Change one only together with the evidence.
- Some commands call a paid model API with a key from the environment. Never put a key in a file, a test or a log.

## Boundaries

- This repository is public. Keep credentials, client or personal data, and text from a private repository out of its files, commit messages and pull requests.
- Owner: Broomva. Work is tracked as a ticket in the Broomva team in Linear; name the ticket in the branch and in the pull request.
