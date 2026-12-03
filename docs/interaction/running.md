# Running the interaction test

Start from the repository root. The `registered-interaction` tag must identify
the registered commit, and that commit must be HEAD or an ancestor of HEAD.
Use a clean work tree, including untracked files that Git does not ignore.
The guard also refuses ignored files under `src/` or `interaction/`, except
for regular `.pyc` files inside `__pycache__` directories.
Have the pinned sources and training file in place and use the locked
environment with the dependencies for both services.

The decision client reads `TYPESAFE_API_KEY`. The chat client uses
`ZOON_VERTEX_PROJECT` and Google Cloud application-default credentials. If you set
`ZOON_INTERACTION_DATA` to choose a run storage directory, use the same directory
throughout the run.

## Run in order

```sh
python -m zoon.interaction.run calibrate
python -m zoon.interaction.run closed-loop
python -m zoon.interaction.run recall
python -m zoon.interaction.run held-out
python -m zoon.interaction.run report
```

Every command prints its step status. The calling steps print decision-model
call counts, token totals and spending. A terminal ending prints both
no-verdict outcomes and the reason. The commands also print the following details on ordinary completion.

- `calibrate` prints the fitted recalibration numbers and the disguise measures.
- `closed-loop` prints chat status and the number of simulation logs.
- `recall` prints chat status, why recall stopped, and each question's status,
  flag and reply.
- `held-out` prints chat status. This step opens the held-out groups and saves the
  scores for the report.
- `report` writes `docs/interaction/result.md` and prints a message if a declared
  repair changes the result. Read the verdicts, scores and digests in that file.

## Resume or repair

Repeat an interrupted command with the same storage directory. The run keeps
recorded answers and asks for missing ones. Once `held-out` first saves its start
time, it has 30 days to finish, measured by the machine's UTC clock. If it runs
out of time, repeat `held-out` once more to record the time-limit outcome.
Then run `report` to publish the scores already computed and both no-verdict
outcomes.

```sh
python -m zoon.interaction.run held-out
python -m zoon.interaction.run report
```

Interruptions before `held-out` have no time limit.

If a transcript has a torn final line, remove only the bytes after its last
newline. If it has no newline, cut it back to empty. Record the cut and its byte
count in the result commit message, then repeat the command. If a guarded output
needs restoring, put back a regular file with exactly the recorded bytes at the
recorded path and repeat the command. Keep the saved step state and transcripts
in place.

Commit a permitted code repair before repeating or continuing a step. Declare
the new snapshot with `--repair REASON`, replacing `REASON` with a quoted,
nonempty reason. The run records the reason, commit, changed files and digests
against the registered commit. For example, to resume held-out scoring after a
repair or to report after a repair, use the applicable command below.

```sh
python -m zoon.interaction.run held-out --repair REASON
python -m zoon.interaction.run report --repair REASON
```

If the step cannot be completed within the permitted repairs, stop and publish
both no-verdict outcomes and the reason in the repository by hand.

## Ending the chat arm

```sh
python -m zoon.interaction.run closed-loop --end-chat REASON
python -m zoon.interaction.run recall --end-chat REASON
```

Use the flag only on the same unfinished step, before `held-out` starts, after
the step saves a chat request interruption or already has an ending saved.
Give a nonempty reason. The new attempt ends chat only if its chat request
fails before any new generating request returns a reply. The run records the
reason and failure details, keeps the answers already recorded, and removes
chat scores. An existing ending is retained. Keep the project identifier out of
both repair and ending reasons.

## Commit the result

Inspect the result and stage it explicitly.

```sh
git add -f docs/interaction/result.md
```

Commit the result file alone. After a declared repair, `report` rewrites the file
if the result was already committed. Inspect and commit the rewritten file alone
as well.
