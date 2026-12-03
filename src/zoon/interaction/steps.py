"""Guarded simulation and recognition steps, with durable chat-only endings."""

import os
from collections.abc import Callable
from dataclasses import asdict
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

from zoon.interaction import (
    budget,
    chat,
    data,
    decisions,
    held_out,
    kernel,
    registered,
    report,
    score,
    simulation,
)
from zoon.interaction.guard import (
    ORDER,
    Guard,
    Outcome,
    StateReplacedError,
    checkpoint,
    digest,
    encoded,
    operator_reason,
)
from zoon.pilot import clients


class PreflightClient:
    def __init__(self, client: chat.Client) -> None:
        self.client = client
        self.ready = False
        self.succeeded = False

    def ask(self, text: str) -> chat.Response:
        if not self.ready:
            preflight = getattr(self.client, "preflight", None)
            if callable(preflight):
                preflight()
            self.ready = True
        response = self.client.ask(text)
        self.succeeded = True
        return response


class Steps:
    def __init__(
        self,
        guard: Guard,
        client: clients.Client,
        *,
        decision_cap: Decimal | None = None,
        chat_client: chat.Client | None = None,
        groups: int = score.SIMULATED_GROUPS,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        self.guard, self.client = guard, client
        self.decision_cap = budget.DECISION_CAP if decision_cap is None else decision_cap
        self.chat_cap = budget.chat_cap()
        self.chat_client = chat_client
        self.clock = clock or (lambda: datetime.now(UTC))
        if type(groups) is not int or not 1 <= groups <= score.SIMULATED_GROUPS:
            raise ValueError("simulation group count is outside the registered ensemble")
        if guard.mode == "live" and groups != score.SIMULATED_GROUPS:
            raise ValueError("live simulation requires the registered ensemble")
        self.groups = groups
        self.payload: dict[str, Any] = {}
        self.step = ""
        self.ended = False
        self.previous_ending: dict[str, Any] | None = None
        self.prior_chat: dict[str, Any] | None = None
        self.decision: decisions.Session | None = None
        self.session: chat.Session | None = None
        guard.register_transcripts("decision")
        self.families = ("decision", "chat") if guard.run_chat else ("decision",)
        if guard.run_chat:
            guard.register_transcript("chat", self.chat_checkpoint)

    def transcript(self, *, read_only: bool = True) -> chat.Transcript:
        return chat.Transcript(
            self.guard.transcript_directory,
            chat.RunIdentity(
                self.guard.registered_commit, "stub" if self.guard.mode == "stub" else "live"
            ),
            read_only=read_only,
        )

    def chat_checkpoint(self, keys: list[str] | None) -> dict[str, Any]:
        transcript = self.transcript()
        entries = {digest(encoded(asdict(k))): asdict(e) for k, e in transcript.entries.items()}
        selected = sorted(entries) if keys is None else keys
        if selected != sorted(set(selected)) or any(k not in entries for k in selected):
            raise clients.GuardRefusal("chat checkpoint is missing or duplicates records")
        return {"keys": selected, "digest": digest(encoded([entries[k] for k in selected]))}

    def chat_record(self) -> dict[str, Any]:
        if self.prior_chat is not None:
            endings = self.payload.get("chat_endings", [])
            cause = self.prior_chat["cause"] or (endings[0]["cause"] if endings else None)
            return {
                **self.prior_chat,
                "cause": cause,
                "status": "unusable" if cause else self.prior_chat["status"],
                "endings": self.prior_chat["endings"] + endings,
            }
        endings = self.payload.get("chat_endings", [])
        if not self.guard.run_chat:
            return {
                "cause": endings[0]["cause"],
                "status": "unusable",
                "endings": endings,
                "answered_decisions": 0,
                "calls": 0,
                "input_tokens": 0,
                "output_tokens": 0,
                "thinking_tokens": 0,
                "spending": "0",
            }
        transcript = self.session.transcript if self.session else self.transcript()
        raw = transcript.read_bytes()
        cause = chat.status(transcript, self.chat_cap)
        reported = (endings[0]["cause"] if endings else None) or (cause.name if cause else None)
        if self.step == "recall":
            prior = self.guard.state("closed-loop")
            if prior:
                reported = prior["payload"]["chat"]["cause"] or reported
        return {
            "cause": reported,
            "status": "unusable" if reported else "usable",
            "endings": endings,
            "answered_decisions": sum(
                key.kind == "decision"
                and chat.points(entry.response.text, chat.GAMES[key.game].endowments[key.seat])
                is not None
                for key, entry in transcript.entries.items()
            ),
            "calls": len(transcript.entries),
            "input_tokens": sum(e.response.input_tokens for e in transcript.entries.values()),
            "output_tokens": sum(e.response.output_tokens for e in transcript.entries.values()),
            "thinking_tokens": sum(e.response.thinking_tokens for e in transcript.entries.values()),
            "spending": str(transcript.spent),
            "transcript": {
                "path": transcript.path.relative_to(self.guard.storage).as_posix(),
                "digest": digest(raw),
                "lines": raw.count(b"\n"),
            },
        }

    def save(self, status: str = "running", reason: str = "") -> dict[str, Any]:
        if self.decision:
            transcript = self.decision.transcript
            responses = [e.response for e in transcript.entries.values()]
            self.payload.update(
                calls=len(responses),
                input_tokens=sum(r.input_tokens for r in responses),
                output_tokens=sum(r.output_tokens for r in responses),
                spending=str(transcript.spent),
                versions=sorted({r.version for r in responses}),
                transcript=checkpoint(transcript),
            )
        self.payload["chat"] = self.chat_record()
        if self.step != "held-out":
            transcript = None
            if self.guard.run_chat:
                transcript = self.session.transcript if self.session else self.transcript()
            self.payload["recall"] = [asdict(reply) for reply in chat.read_recall(transcript)]
        payload = self.payload
        if self.step == "held-out" and "first_started" not in payload:
            payload = {**payload, "first_started": self._utc_now().isoformat()}
        result = self.guard.save(
            self.step, payload, families=self.families, status=status, reason=reason
        )
        self.payload = payload
        return result

    def open_chat(self) -> chat.Session:
        transcript = self.transcript(read_only=False)
        client = self.chat_client
        if client is None:
            client = (
                chat.StubClient() if self.guard.mode == "stub" else chat.VertexClient(chat.post)
            )
            if isinstance(client, chat.StubClient):
                # Restore the stub's stream from durable receipts in a new process.
                for key in transcript.entries:
                    if key.kind == "decision":
                        client.rng.randrange(chat.GAMES[key.game].endowments[key.seat] + 1)
        self.session = chat.Session(transcript, PreflightClient(client), self.chat_cap)
        return self.session

    def execute(
        self, step: str, repair: str | None = None, end_chat: str | None = None
    ) -> dict[str, Any]:
        if step not in ("closed-loop", "recall", "held-out"):
            raise clients.GuardRefusal("unknown or unimplemented step")
        if end_chat is not None and not self.guard.run_chat:
            raise clients.GuardRefusal("--end-chat is unavailable because the chat arm is not run")
        if step == "held-out" and end_chat is not None:
            raise clients.GuardRefusal("ending chat is accepted only for closed-loop or recall")
        if end_chat is not None and not end_chat.strip():
            raise clients.GuardRefusal("ending chat requires a nonempty reason")
        operator_reason(end_chat)
        self.step = step
        with self.guard.lock():
            self.guard.before(step, repair)
            old = self.guard.state(step)
            if end_chat is not None and not (
                old
                and (
                    (
                        old["status"] == "interrupted"
                        and chat.failure_class(old["reason"]) is not None
                    )
                    or any(e["step"] == step for e in old["payload"].get("chat_endings", []))
                )
            ):
                raise clients.GuardRefusal(
                    "flag is accepted only after an attempt of this step "
                    "that a chat request failure interrupted; repeat this step without --end-chat"
                )
            self.previous_ending = (
                next((e for e in old["payload"].get("chat_endings", []) if e["step"] == step), None)
                if old
                else None
            )
            self.ended = False
            self.payload = old["payload"] if old else {}
            self.session = None
            self.decision = None
            self.prior_chat = None
            session: chat.Session | None = None
            if (
                not self.guard.run_chat
                and step == "closed-loop"
                and not self.payload.get("chat_endings")
            ):
                self.add_ending(chat.Cause.NOT_RUN.name)
            try:
                self.decision = decisions.Session(
                    self.guard.transcript_directory,
                    self.client,
                    self.decision_cap,
                    self.guard.identity,
                )
                self.guard.transcripts["decision"] = self.decision.transcript
                if step == "held-out":
                    self.prior_chat = self.guard.recall_chat_record()
                elif self.guard.run_chat:
                    session = self.open_chat()
                if step == "recall":
                    prior = self.guard.state("closed-loop")
                    if prior is None:
                        raise clients.GuardRefusal("completed simulation is required")
                    self.payload.setdefault(
                        "chat_endings", prior["payload"].get("chat_endings", []).copy()
                    )
                self.save()
                if step == "held-out":
                    if self.time_limit_reached():
                        return self.terminal(Outcome.TIME_LIMIT)
                    result = self.held_out()
                    if isinstance(result, Outcome):
                        return self.terminal(result)
                    self.payload.update(result)
                    if self.time_limit_reached():
                        return self.terminal(Outcome.TIME_LIMIT)
                elif step == "closed-loop":
                    self.closed_loop(session, end_chat)
                elif session is not None:
                    self.recall(session, end_chat)
                else:
                    self.payload["stopped_by"] = self.payload["chat"]["cause"]
                return self.save("completed")
            except BaseException as error:
                if (
                    end_chat is not None
                    and session is not None
                    and isinstance(session.client, PreflightClient)
                    and session.client.succeeded
                ):
                    print("[chat ending] flag used up: a chat request succeeded in this attempt")
                if isinstance(error, StateReplacedError):
                    raise
                self.session = None
                if isinstance(error, clients.TerminalStop) and error.reason in (
                    clients.StopReason.WITHDRAWN,
                    clients.StopReason.VERSION,
                    clients.StopReason.CAP,
                ):
                    self.payload["outcome"] = {
                        "H2": "no verdict",
                        "H3": "no verdict",
                        "reason": error.reason.name,
                    }
                    return self.save("terminal", error.reason.value)
                if chat.failure_class(error) is not None:
                    self.payload["chat_request_failures"] = (
                        self.payload.get("chat_request_failures", 0) + 1
                    )
                self.save(
                    "interrupted",
                    next(
                        (
                            kind.__name__
                            for kind in chat.CHAT_REQUEST_FAILURES
                            if chat.failure_class(error) == chat.failure_class(kind.__name__)
                        ),
                        type(error).__name__,
                    ),
                )
                if isinstance(error, decisions.StorageFault):
                    raise clients.StepFailure("could not persist decision transcript") from None
                raise

    def publish_report(self, repair: str | None) -> dict[str, Any]:
        with self.guard.lock():
            self.guard.before("report", repair)
            states = [state for name in ORDER[:-1] if (state := self.guard.state(name))]
            replay = self.replay_bands()
            outcome = report.verdicts(states, replay)
            directory = self.guard.root / "interaction"
            manifest = directory / "data-manifest.json"
            laws = registered.read_fitted(directory / "fitted.json", manifest)
            amounts = registered.read_amounts(directory / "amounts.json", manifest)
            chat_status = self.report_chat_status(states)
            null = report.null_checks(laws["zoon"], amounts)
            fitted = {arm: law.candidate.count for arm, law in laws.items()}

            def render(record: report.Record) -> bytes:
                return report.render(outcome, replay, null, states, fitted, record, chat_status)

            record = report.Record(
                self.guard.registered_commit,
                {n: v for n, v in self.guard.differences.items() if n != report.RESULT_PATH},
                self.guard.repairs,
            )
            raw = render(record)
            if self.guard.run_chat:
                chat.protect(raw.decode())
            old = self.guard.state("report")
            prior = self.report_before_repairs(record, old)
            result = self.guard.save(
                "report",
                {"outcome": outcome, "digest": digest(raw), "chat": chat_status},
                families=self.families,
                status="completed",
                report_before_repairs=digest(render(prior)) if prior is not None else None,
            )
            path = self.guard.root / report.RESULT_PATH
            if self.write_report(path, raw):
                print("[report] Result changed. Rewrote the existing file.")
            elif old and old["payload"]["digest"] != result["payload"]["digest"]:
                print("[report] Result changed after a declared repair.")
            return result

    @staticmethod
    def report_before_repairs(
        record: report.Record, old: dict[str, Any] | None
    ) -> report.Record | None:
        if old is None:
            return None
        count = next((r["number"] for r in record.repairs if r["digest"] == old["repair"]), 0)
        new_repairs = record.repairs[count:]
        if not new_repairs:
            return None
        # Rebuild with only the new repairs undone. Other changes must still match the old digest.
        differences = dict(record.differences)
        for repair in new_repairs:
            for name in repair["files"]:
                if name in old["differences"]:
                    differences[name] = old["differences"][name]
                else:
                    differences.pop(name, None)
        return report.Record(record.registered, differences, record.repairs[:count])

    def report_chat_status(self, states: list[dict[str, Any]]) -> dict[str, str | None]:
        status = report.chat_status(states)
        if status["status"] != "usable":
            return status
        try:
            self.replay_chat(states)
        except chat.StorageInterruption:
            raise
        except (
            chat.Unusable,
            chat.GuardRefusal,
            chat.Interruption,
            ValueError,
            LookupError,
            TypeError,
        ):
            return {"status": "unusable", "cause": chat.Cause.REPLAY.name}
        return status

    def replay_bands(self) -> dict[str, str]:
        closed = self.guard.state("closed-loop")
        if closed is None:
            return {}
        payload = closed["payload"]
        logs, faults = simulation.band_inventory(
            self.guard, payload, complete=closed["status"] == "completed"
        )
        checks: dict[str, str] = {}
        store = simulation.Store(self.guard, payload, self.save)
        entries = self.guard.transcripts["decision"].entries
        calibration = None
        for arm_faults in faults.values():
            for name, reason in arm_faults.items():
                if name in payload["digests"]:
                    store.read(name, payload["digests"][name])
                checks[f"game log {name} ({reason})"] = "failed"
        for name, arm, expected in sorted(
            (name, arm, expected)
            for arm, digests in logs.items()
            for name, expected in digests.items()
        ):
            try:
                replayed, _ = simulation.replay_band(store, name, expected, arm)
            except simulation.ReplayFault:
                checks[f"game log {name}"] = "failed"
                continue
            checks[f"game log {name}"] = "passed"
            if arm == "prompted":
                if calibration is None:
                    calibration = simulation.read_recalibration(self.guard)
                try:
                    matched = report.prompted_matches(replayed, calibration, entries)
                except Exception:
                    matched = False
                checks[f"prompted transcript {name}"] = "passed" if matched else "failed"
        return checks

    def replay_chat(self, states: list[dict[str, Any]]) -> None:
        receipt = report.payload_for(states, "recall")["chat"]["transcript"]
        rebuild = chat.recorded_game_rebuilder(
            self.transcript(), receipt["digest"], receipt["lines"]
        )
        logs = report.payload_for(states, "closed-loop").get("chat_logs", {})
        if not logs:
            raise chat.Unusable(chat.Cause.REPLAY)
        for name, expected in sorted(logs.items()):
            path = Path(name)
            cell = path.parent.name
            group = f"{score.SIMULATION_PREFIX}|{cell}|{int(path.stem)}"
            rebuild(kernel.GAMES[cell], group, expected)

    @staticmethod
    def write_report(path: Path, raw: bytes) -> bool:
        if path.is_symlink() or path.parent.resolve() != path.parent:
            raise clients.GuardRefusal("report output cannot use a symlink")
        existed = path.is_file()
        if existed and path.read_bytes() == raw:
            return False
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=path.parent, delete=False) as handle:
            temporary = Path(handle.name)
            try:
                handle.write(raw)
                handle.flush()
                os.fsync(handle.fileno())
                handle.close()
                temporary.replace(path)
            finally:
                temporary.unlink(missing_ok=True)
        descriptor = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
        return existed

    def _utc_now(self) -> datetime:
        return self.clock().astimezone(UTC)

    def time_limit_reached(self) -> bool:
        first_started = datetime.fromisoformat(self.payload["first_started"])
        return self._utc_now() - first_started > timedelta(days=30)

    def terminal(self, outcome: Outcome) -> dict[str, Any]:
        self.payload["outcome"] = {"H2": "no verdict", "H3": "no verdict", "reason": outcome.name}
        return self.save("terminal", outcome.value)

    def held_out(self) -> dict[str, Any] | Outcome:
        try:
            groups = held_out.read_groups(self.guard)
        except data.RecordFault:
            return Outcome.RECORDS
        coded = held_out.coded_scores(self.guard, groups)
        alone = held_out.comparison(
            held_out.h2_difference(groups, coded["zoon"], coded["alone"]), score.H2_THRESHOLD
        )
        self.payload["h2"] = {"alone": alone}
        closed = self.guard.state("closed-loop")
        if closed is None:
            raise clients.GuardRefusal("completed simulation is required")
        store = simulation.Store(self.guard, closed["payload"], self.save)
        arms = held_out.band_ensembles(store, closed["payload"])
        if self.prior_chat is None:
            raise clients.GuardRefusal("completed recall is required")
        if self.prior_chat["status"] == "usable" and self.previous_ending is None:
            try:
                arms["chat"] = held_out.chat_ensemble(
                    self.transcript(),
                    self.prior_chat["transcript"],
                    closed["payload"].get("chat_logs", {}),
                )
            except chat.StorageInterruption:
                raise
            except (
                chat.Unusable,
                chat.GuardRefusal,
                chat.Interruption,
                ValueError,
                LookupError,
                TypeError,
            ):
                self.add_ending(chat.Cause.REPLAY.name)
        h3, summaries, chat_comparison = held_out.h3_comparisons(groups, arms)
        self.payload.update(h3=h3, summaries=summaries, chat_comparison=chat_comparison)
        below_floor = {arm: values.raised_choices for arm, values in coded.items()}
        alone_rescored = held_out.h2_difference(
            groups,
            coded["zoon"],
            coded["alone"],
            candidate_floor=score.RESCORING_FLOOR,
            other_floor=score.RESCORING_FLOOR,
        ).tolist()
        self.payload.update(below_floor=below_floor, h2_rescored={"alone": alone_rescored})
        self.payload["coverage"] = held_out.coverage(groups, arms)
        self.payload["game_left_out"] = held_out.game_left_out(self.guard, groups, coded)
        self.payload["against_chance"] = held_out.against_chance(groups)
        self.save()
        baseline = self.open_loop(groups, coded["zoon"])
        prompted_comparison = held_out.comparison(
            held_out.h2_difference(groups, coded["zoon"], baseline), score.H2_THRESHOLD
        )
        return {
            "h2": {"alone": alone, "prompted": prompted_comparison},
            "below_floor": {**below_floor, "prompted": baseline.raised_choices},
            "h2_rescored": {
                "alone": alone_rescored,
                "prompted": held_out.h2_difference(
                    groups, coded["zoon"], baseline, candidate_floor=score.RESCORING_FLOOR
                ).tolist(),
            },
            "outcome": {
                "H2": score.hypothesis_verdict(alone["verdict"], prompted_comparison["verdict"]),
                "H3": score.hypothesis_verdict(
                    h3["alone"]["verdict"] if "alone" in h3 else None,
                    h3["prompted"]["verdict"] if "prompted" in h3 else None,
                ),
            },
        }

    def open_loop(self, groups: list[data.Group], observed: score.Decisions) -> score.Decisions:
        if self.decision is None:
            raise clients.GuardRefusal("a guarded decision session is required")
        recalibration = simulation.read_recalibration(self.guard)
        return held_out.prompted_scores(groups, observed, self.decision, recalibration)

    def closed_loop(self, session: chat.Session | None, end_chat: str | None) -> None:
        if self.decision is None:
            raise clients.GuardRefusal("a guarded decision session is required")
        store = simulation.Store(self.guard, self.payload, self.save)
        store.verify()
        store.bands(self.decision, self.groups)
        try:
            if session is None or self.payload.get("chat_endings"):
                return
            session.check()
            store.chat(session, self.groups)
        except chat.CHAT_REQUEST_FAILURES as error:
            self.operator_ending(end_chat, error)
        except chat.Unusable as error:
            if error.cause in (chat.Cause.WITHDRAWN, chat.Cause.REPLAY):
                self.add_ending(error.cause.name)
                self.save()

    def recall(self, session: chat.Session, end_chat: str | None) -> None:
        endings = self.payload["chat_endings"]
        for ending in endings:
            if ending["cause"] == "WITHDRAWN" or ending["step"] == "recall":
                self.payload["stopped_by"] = ending["cause"]
                return
        try:
            result = chat.recall(session)
        except chat.CHAT_REQUEST_FAILURES as error:
            self.operator_ending(end_chat, error)
            self.payload["stopped_by"] = "OPERATOR"
            return
        if result.stopped_by == chat.Cause.WITHDRAWN:
            self.add_ending("WITHDRAWN")
            self.save()
        self.payload["stopped_by"] = result.stopped_by.name if result.stopped_by else None

    def add_ending(self, cause: str, **details: Any) -> None:
        self.payload.setdefault("chat_endings", []).append(
            {"cause": cause, "step": self.step, **details}
        )

    def operator_ending(
        self,
        reason: str | None,
        error: chat.TransportInterruption | chat.ConfigurationInterruption | chat.SecretRefusal,
    ) -> None:
        if reason is None or (
            self.session is not None
            and isinstance(self.session.client, PreflightClient)
            and self.session.client.succeeded
        ):
            raise
        self.ended = True
        self.payload["chat_request_failures"] = self.payload.get("chat_request_failures", 0) + 1
        details: dict[str, Any] = {
            "failure_class": chat.failure_class(error),
            "failure_stage": getattr(error, "stage", None),
            "last_status": getattr(error, "last_status", None),
        }
        if self.step == "recall":
            assert self.session is not None
            details["answered_recall"] = sum(
                key.kind == "recall" for key in self.session.transcript.entries
            )
        self.add_ending(
            "OPERATOR",
            chat_request_failures=self.payload["chat_request_failures"],
            **details,
            reason=reason,
            answered_decisions=self.chat_record()["answered_decisions"],
        )
        self.save()
        print(f"[chat ending] {encoded(self.payload['chat_endings'][-1]).decode()}")
