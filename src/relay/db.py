"""
db.py - the SQLite store. One file, no server, all SQL in this one place.

Why SQLite: the assessment says everything runs locally and the README must work in
three commands. Python ships with sqlite3, so there is nothing to install. If this
ever needs Postgres, only this file changes.

How "safe to re-run" is enforced HERE, not by hoping callers behave:
  * events, alerts, drafts, review items use PRIMARY KEY / UNIQUE ids that are
    deterministic, and inserts are INSERT OR IGNORE -> the second insert is a no-op
  * a message draft has a UNIQUE idempotency_key -> the same message is never drafted twice
  * mark_sent() succeeds only once, and only for an approved draft -> never sent twice
  * seen file hashes are stored, so a repeated sheet is recognised
  * transaction() makes a day all-or-nothing: if anything fails, nothing is kept

Each row keeps the full pydantic object as JSON plus a few plain columns to filter on.
"""
from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import TypeVar

from pydantic import BaseModel

from .models import (
    Alert, AlertStatus, Approval, ApprovalSubject, MessageDraft, MessageStatus, PlanStatus,
    PlanVersion, ReviewItem, ReviewStatus, TraceEntry, TraineeState, UpdateEvent,
)

M = TypeVar("M", bound=BaseModel)

SCHEMA = """
CREATE TABLE IF NOT EXISTS files        (hash TEXT PRIMARY KEY, file TEXT, day INTEGER, seen_at TEXT);
CREATE TABLE IF NOT EXISTS days         (day INTEGER PRIMARY KEY, status TEXT, finished_at TEXT);
CREATE TABLE IF NOT EXISTS plans        (project_code TEXT, version INTEGER, status TEXT, body TEXT,
                                         PRIMARY KEY (project_code, version));
CREATE TABLE IF NOT EXISTS trainees     (trainee_id TEXT PRIMARY KEY, stage TEXT, body TEXT);
CREATE TABLE IF NOT EXISTS events       (event_id TEXT PRIMARY KEY, day INTEGER, trainee_id TEXT, kind TEXT,
                                         applied INTEGER, body TEXT);
CREATE TABLE IF NOT EXISTS alerts       (alert_id TEXT PRIMARY KEY, day INTEGER, kind TEXT, trainee_id TEXT,
                                         status TEXT, body TEXT);
CREATE TABLE IF NOT EXISTS review_items (item_id TEXT PRIMARY KEY, day INTEGER, kind TEXT, trainee_id TEXT,
                                         status TEXT, body TEXT);
CREATE TABLE IF NOT EXISTS drafts       (draft_id TEXT PRIMARY KEY, idempotency_key TEXT UNIQUE, kind TEXT,
                                         status TEXT, day INTEGER, body TEXT);
CREATE TABLE IF NOT EXISTS approvals    (approval_id TEXT PRIMARY KEY, subject_type TEXT, subject_id TEXT,
                                         decision TEXT, body TEXT);
CREATE TABLE IF NOT EXISTS trace        (id INTEGER PRIMARY KEY AUTOINCREMENT, run_id TEXT, day INTEGER,
                                         agent TEXT, body TEXT);
CREATE TABLE IF NOT EXISTS llm_cache    (key TEXT PRIMARY KEY, response TEXT, created_at TEXT);
"""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class Store:
    def __init__(self, path: str | Path = ":memory:"):
        if str(path) != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.path = str(path)
        self.conn = sqlite3.connect(self.path, check_same_thread=False)   # Streamlit uses threads
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(SCHEMA)
        self._depth = 0

    def close(self) -> None:
        self.conn.close()

    def __enter__(self) -> "Store":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    # ------------------------------------------------------------------ plumbing
    @contextmanager
    def transaction(self) -> Iterator[None]:
        """All-or-nothing block. Nested use joins the outer transaction."""
        if self._depth == 0:
            self.conn.execute("BEGIN")
        self._depth += 1
        try:
            yield
        except BaseException:
            self._depth -= 1
            if self._depth == 0:
                self.conn.rollback()
            raise
        else:
            self._depth -= 1
            if self._depth == 0:
                self.conn.commit()

    def _run(self, sql: str, args: tuple = ()) -> sqlite3.Cursor:
        cur = self.conn.execute(sql, args)
        if self._depth == 0:
            self.conn.commit()
        return cur

    @staticmethod
    def _load(model: type[M], row: sqlite3.Row) -> M:
        return model.model_validate_json(row["body"])

    # ------------------------------------------------------------------ files and days
    def seen_hashes(self) -> dict[str, str]:
        """hash -> file name, in the shape ingest.load_day(seen_hashes=...) expects."""
        return {r["hash"]: r["file"] for r in self.conn.execute("SELECT hash, file FROM files")}

    def mark_files(self, file_hashes: dict[str, str], day: int) -> None:
        """file_hashes is {file name: hash} (DayInput.file_hashes). Already-known hashes are ignored."""
        for file, h in file_hashes.items():
            self._run("INSERT OR IGNORE INTO files VALUES (?,?,?,?)", (h, file, day, _now()))

    def mark_day_done(self, day: int) -> None:
        self._run("INSERT OR REPLACE INTO days VALUES (?,?,?)", (day, "done", _now()))

    def days_done(self) -> list[int]:
        return [r["day"] for r in self.conn.execute("SELECT day FROM days WHERE status='done' ORDER BY day")]

    # ------------------------------------------------------------------ plans
    def save_plan(self, plan: PlanVersion) -> None:
        self._run("INSERT OR REPLACE INTO plans VALUES (?,?,?,?)",
                  (plan.project_code, plan.version, plan.status.value, plan.model_dump_json()))

    def get_plan(self, project_code: str, version: int) -> PlanVersion | None:
        r = self.conn.execute("SELECT body FROM plans WHERE project_code=? AND version=?",
                              (project_code, version)).fetchone()
        return self._load(PlanVersion, r) if r else None

    def live_plan(self, project_code: str) -> PlanVersion | None:
        r = self.conn.execute("SELECT body FROM plans WHERE project_code=? AND status=? ORDER BY version DESC LIMIT 1",
                              (project_code, PlanStatus.LIVE.value)).fetchone()
        return self._load(PlanVersion, r) if r else None

    def plan_versions(self, project_code: str) -> list[PlanVersion]:
        return [self._load(PlanVersion, r) for r in
                self.conn.execute("SELECT body FROM plans WHERE project_code=? ORDER BY version", (project_code,))]

    def make_plan_live(self, project_code: str, version: int) -> PlanVersion:
        """Promote a version to live and mark the old live one superseded, in one step.
        A live plan is never edited in place: a change is always a new version."""
        with self.transaction():
            new = self.get_plan(project_code, version)
            if new is None:
                raise KeyError(f"plan {project_code} v{version} does not exist")
            old = self.live_plan(project_code)
            if old and old.version != version:
                old.status = PlanStatus.SUPERSEDED
                self.save_plan(old)
                new.supersedes = old.version
            new.status = PlanStatus.LIVE
            self.save_plan(new)
        return new

    # ------------------------------------------------------------------ trainees
    def save_trainee(self, state: TraineeState) -> None:
        self._run("INSERT OR REPLACE INTO trainees VALUES (?,?,?)",
                  (state.trainee_id, state.stage.value, state.model_dump_json()))

    def get_trainee(self, trainee_id: str) -> TraineeState | None:
        r = self.conn.execute("SELECT body FROM trainees WHERE trainee_id=?", (trainee_id,)).fetchone()
        return self._load(TraineeState, r) if r else None

    def all_trainees(self) -> list[TraineeState]:
        return [self._load(TraineeState, r) for r in
                self.conn.execute("SELECT body FROM trainees ORDER BY trainee_id")]

    # ------------------------------------------------------------------ events
    def add_event(self, e: UpdateEvent) -> bool:
        """True if new, False if this exact event (same deterministic id) was already stored."""
        cur = self._run("INSERT OR IGNORE INTO events VALUES (?,?,?,?,?,?)",
                        (e.event_id, e.day, e.trainee_id, e.kind.value, int(e.applied), e.model_dump_json()))
        return cur.rowcount == 1

    def events(self, *, day: int | None = None, trainee_id: str | None = None,
               kind: str | None = None, applied: bool | None = None) -> list[UpdateEvent]:
        sql, args = "SELECT body FROM events WHERE 1=1", []
        for col, val in (("day", day), ("trainee_id", trainee_id), ("kind", kind),
                         ("applied", None if applied is None else int(applied))):
            if val is not None:
                sql += f" AND {col}=?"
                args.append(val)
        return [self._load(UpdateEvent, r) for r in self.conn.execute(sql + " ORDER BY day, event_id", args)]

    def mark_event_applied(self, event_id: str) -> None:
        r = self.conn.execute("SELECT body FROM events WHERE event_id=?", (event_id,)).fetchone()
        if r:
            e = self._load(UpdateEvent, r)
            e.applied = True
            self._run("UPDATE events SET applied=1, body=? WHERE event_id=?", (e.model_dump_json(), event_id))

    # ------------------------------------------------------------------ alerts
    def add_alert(self, a: Alert) -> bool:
        cur = self._run("INSERT OR IGNORE INTO alerts VALUES (?,?,?,?,?,?)",
                        (a.alert_id, a.day, a.kind.value, a.trainee_id, a.status.value, a.model_dump_json()))
        return cur.rowcount == 1

    def alerts(self, *, status: AlertStatus | None = None, day: int | None = None,
               trainee_id: str | None = None) -> list[Alert]:
        sql, args = "SELECT body FROM alerts WHERE 1=1", []
        for col, val in (("status", status.value if status else None), ("day", day), ("trainee_id", trainee_id)):
            if val is not None:
                sql += f" AND {col}=?"
                args.append(val)
        return [self._load(Alert, r) for r in self.conn.execute(sql + " ORDER BY day, alert_id", args)]

    def set_alert_status(self, alert_id: str, status: AlertStatus) -> None:
        r = self.conn.execute("SELECT body FROM alerts WHERE alert_id=?", (alert_id,)).fetchone()
        if r:
            a = self._load(Alert, r)
            a.status = status
            self._run("UPDATE alerts SET status=?, body=? WHERE alert_id=?", (status.value, a.model_dump_json(), alert_id))

    # ------------------------------------------------------------------ human review queue
    def add_review_item(self, i: ReviewItem) -> bool:
        cur = self._run("INSERT OR IGNORE INTO review_items VALUES (?,?,?,?,?,?)",
                        (i.item_id, i.day, i.kind.value, i.trainee_id, i.status.value, i.model_dump_json()))
        return cur.rowcount == 1

    def review_items(self, *, status: ReviewStatus | None = None) -> list[ReviewItem]:
        sql, args = "SELECT body FROM review_items", []
        if status:
            sql += " WHERE status=?"
            args.append(status.value)
        return [self._load(ReviewItem, r) for r in self.conn.execute(sql + " ORDER BY day, item_id", args)]

    def resolve_review_item(self, item_id: str, resolution: str) -> None:
        r = self.conn.execute("SELECT body FROM review_items WHERE item_id=?", (item_id,)).fetchone()
        if r:
            i = self._load(ReviewItem, r)
            i.status, i.resolution = ReviewStatus.RESOLVED, resolution
            self._run("UPDATE review_items SET status=?, body=? WHERE item_id=?",
                      (i.status.value, i.model_dump_json(), item_id))

    # ------------------------------------------------------------------ message drafts
    def add_draft(self, d: MessageDraft) -> bool:
        """False if a draft with the same idempotency_key already exists (nothing is duplicated)."""
        cur = self._run("INSERT OR IGNORE INTO drafts VALUES (?,?,?,?,?,?)",
                        (d.draft_id, d.idempotency_key, d.kind.value, d.status.value, d.created_day, d.model_dump_json()))
        return cur.rowcount == 1

    def get_draft(self, draft_id: str) -> MessageDraft | None:
        r = self.conn.execute("SELECT body FROM drafts WHERE draft_id=?", (draft_id,)).fetchone()
        return self._load(MessageDraft, r) if r else None

    def drafts(self, *, status: MessageStatus | None = None, day: int | None = None) -> list[MessageDraft]:
        sql, args = "SELECT body FROM drafts WHERE 1=1", []
        for col, val in (("status", status.value if status else None), ("day", day)):
            if val is not None:
                sql += f" AND {col}=?"
                args.append(val)
        return [self._load(MessageDraft, r) for r in self.conn.execute(sql + " ORDER BY day, draft_id", args)]

    def set_draft_status(self, draft_id: str, status: MessageStatus, body: str | None = None) -> bool:
        """Approve/reject (optionally with an edited body). A SENT draft can never change again."""
        d = self.get_draft(draft_id)
        if d is None or d.status == MessageStatus.SENT:
            return False
        d.status = status
        if body is not None:
            d.body = body
        self._run("UPDATE drafts SET status=?, body=? WHERE draft_id=?", (status.value, d.model_dump_json(), draft_id))
        return True

    def mark_sent(self, draft_id: str) -> bool:
        """True only the first time, and only for an approved draft. This is the 'never send twice' guard."""
        with self.transaction():
            d = self.get_draft(draft_id)
            if d is None or d.status != MessageStatus.APPROVED:
                return False
            d.status = MessageStatus.SENT
            self._run("UPDATE drafts SET status=?, body=? WHERE draft_id=?",
                      (MessageStatus.SENT.value, d.model_dump_json(), draft_id))
        return True

    # ------------------------------------------------------------------ approvals
    def add_approval(self, a: Approval) -> bool:
        cur = self._run("INSERT OR IGNORE INTO approvals VALUES (?,?,?,?,?)",
                        (a.approval_id, a.subject_type.value, a.subject_id, a.decision.value, a.model_dump_json()))
        return cur.rowcount == 1

    def approvals(self, subject_type: ApprovalSubject | None = None) -> list[Approval]:
        sql, args = "SELECT body FROM approvals", []
        if subject_type:
            sql += " WHERE subject_type=?"
            args.append(subject_type.value)
        return [self._load(Approval, r) for r in self.conn.execute(sql + " ORDER BY approval_id", args)]

    # ------------------------------------------------------------------ trace (run log)
    def add_trace(self, t: TraceEntry) -> None:
        self._run("INSERT INTO trace (run_id, day, agent, body) VALUES (?,?,?,?)",
                  (t.run_id, t.day, t.agent, t.model_dump_json()))

    def trace_entries(self, *, day: int | None = None) -> list[TraceEntry]:
        sql, args = "SELECT body FROM trace", []
        if day is not None:
            sql += " WHERE day=?"
            args.append(day)
        return [self._load(TraceEntry, r) for r in self.conn.execute(sql + " ORDER BY id", args)]

    def export_trace_jsonl(self, path: str | Path) -> int:
        """Write the run log as one readable JSON line per step. Returns how many lines."""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        entries = self.trace_entries()
        with open(path, "w", encoding="utf-8") as f:
            for t in entries:
                f.write(json.dumps(json.loads(t.model_dump_json()), ensure_ascii=False) + "\n")
        return len(entries)

    # ------------------------------------------------------------------ model-call cache
    def cache_get(self, key: str) -> str | None:
        r = self.conn.execute("SELECT response FROM llm_cache WHERE key=?", (key,)).fetchone()
        return r["response"] if r else None

    def cache_put(self, key: str, response: str) -> None:
        self._run("INSERT OR IGNORE INTO llm_cache VALUES (?,?,?)", (key, response, _now()))