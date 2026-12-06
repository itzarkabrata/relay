"""
runner.py — daily runner agent (file 10).

Pure code. No model calls. Called once per day, after reader.py has
parsed the text messages.

Steps (in order):
  1. Attendance from vendor sheets  → track.attendance_by_date
  2. Test / retest results          → move track stage via decide_result()
  3. Confirmed text events          → state counters (nudges, no-contact …)
  4. Risk detection                 → Alerts
  5. Drop evaluation                → ReviewItems (coordinator confirms)
  6. Stage derivation               → overall stage updated from track stages

Idempotency guarantee
─────────────────────
Every write is keyed. Running the same day twice = running it once.
  Attendance : keyed on (trainee_id, skill, date_iso). Same value → no-op.
               RESEND with same value → no-op; with a different value → correction.
  Results    : keyed on (trainee_id, skill, date, attempt_kind).
  Text events: keyed on event.event_id (deterministic hash from reader.py).

Exported helpers (call them directly in tests to avoid ingest.py)
─────────────────────────────────────────────────────────────────
  apply_resolved_attendance(skill, for_date, resolved, is_resend, states, out)
  apply_result_rows(skill, for_date, kind_str, rows, states, plan,
                    valid_reason_ids, roster, out)
  apply_text_events(events, states, day, applied_ids, out)

Assumed DayData shape (adjust if ingest.py differs):
  .day         int
  .date        date
  .attendance  list[AttendanceSheet]   .skill, .for_date, .is_resend,
                                        .vendor_id, .rows (for match_sheet)
  .results     list[ResultSheet]       .skill, .for_date, .kind ("test"|"retest"),
                                        .vendor_id, .rows (.trainee_id|.name, .score, .absent)
"""
from __future__ import annotations

import hashlib
from datetime import date, timedelta

from pydantic import BaseModel, Field

from .matching import match_name, match_sheet, resolve_attendance
from .matching import review_items as sheet_review_items
from .models import (
    Alert, AlertKind, AlertStatus, Attempt, AttemptKind, EventKind,
    PlanVersion, ReviewItem, ReviewKind, Severity, Skill, Source, Stage,
    Trainee, TraineeState, TrackStage,
)
from .reader import ReadResult
from .rules import (
    PASS_MARK, decide_result, detect_risks, evaluate_drop, required_skills,
)
from .state_machine import (
    FINAL_TRACK_STAGES, IllegalTransition, apply_derived_stage,
    ensure_track, move_track,
)
from .trace import Tracer, step


# ── tiny helpers ──────────────────────────────────────────────────────────────

def _aid(day: int, kind: str, tid: str | None, extra: str = "") -> str:
    return "al-" + hashlib.sha1(
        f"{day}|{kind}|{tid or ''}|{extra}".encode()).hexdigest()[:10]


def _rid(*parts: str) -> str:
    return "rv-" + hashlib.sha1("|".join(parts).encode()).hexdigest()[:10]


_MISSING = object()   # sentinel for "key not yet in dict"


# ── output model ──────────────────────────────────────────────────────────────

class RunnerOutput(BaseModel):
    day: int
    alerts: list[Alert] = Field(default_factory=list)
    review_items: list[ReviewItem] = Field(default_factory=list)
    applied_events: int = 0
    attendance_rows: int = 0
    attendance_conflicts: int = 0
    result_rows: int = 0
    stage_changes: list[str] = Field(default_factory=list)
    drop_proposals: int = 0
    resend_rows_skipped: int = 0
    notes: list[str] = Field(default_factory=list)

    def _note(self, m: str) -> None:
        self.notes.append(m)

    def _alert(self, **kw) -> None:
        self.alerts.append(Alert(status=AlertStatus.OPEN, **kw))

    def _review(self, **kw) -> None:
        self.review_items.append(ReviewItem(**kw))


# ── 1. Attendance ─────────────────────────────────────────────────────────────

def apply_resolved_attendance(
    skill: Skill,
    for_date: date,
    resolved: dict[str, bool | None],
    is_resend: bool,
    states: dict[str, TraineeState],
    out: RunnerOutput,
    *,
    vendor_id: str = "?",
) -> None:
    """
    Write one vendor sheet's pre-resolved attendance into track states.
    `resolved` is dict[trainee_id, bool | None].  None means conflicting rows.

    This is the testable core. The outer _apply_attendance_sheet calls
    match_sheet first, then passes its output here.
    """
    date_key = for_date.isoformat()

    for tid, new_val in resolved.items():
        state = states.get(tid)
        if not state or state.stage == Stage.DROPPED:
            continue
        track = ensure_track(state, skill)
        if track.stage in FINAL_TRACK_STAGES:
            continue

        existing = track.attendance_by_date.get(date_key, _MISSING)

        if existing is _MISSING:
            # First record for this (trainee, skill, date)
            track.attendance_by_date[date_key] = new_val
            out.attendance_rows += 1
            # First P → move ENROLLED → IN_TRAINING
            if new_val is True and track.stage == TrackStage.ENROLLED:
                try:
                    r = move_track(track, TrackStage.IN_TRAINING,
                                   reason=f"first attendance {date_key}")
                    if r.changed:
                        out.stage_changes.append(
                            f"{tid} {skill.value}: {r.from_state}→{r.to_state}")
                except IllegalTransition:
                    pass

        elif is_resend:
            # RESEND: only write if it corrects a conflict (None → known value).
            # Identical re-send is a no-op. This is how Day-4's SC RESEND is handled:
            # the bytes are the same as day 3, so nothing changes.
            if existing is None and new_val is not None:
                track.attendance_by_date[date_key] = new_val
                out._note(
                    f"resend corrected {tid} {skill.value} {date_key}: None→{new_val}")
            else:
                out.resend_rows_skipped += 1

        elif (existing is not None and new_val is not None and existing != new_val):
            # Genuine conflict (Lakshmi on Day 2: appears as both P and A in SC)
            # CHOICE: set to None rather than guess; Neha resolves.
            track.attendance_by_date[date_key] = None
            out.attendance_conflicts += 1
            out._review(
                item_id=_rid("att_conflict", tid, skill.value, date_key),
                kind=ReviewKind.DUPLICATE_ROW, day=out.day, trainee_id=tid,
                summary=(
                    f"{tid} {skill.value} on {date_key}: conflict — "
                    f"one source says {existing}, another says {new_val}. "
                    f"Check both sheets and correct in the roster."),
                evidence=[Source(file=vendor_id, ref=date_key)],
            )


def _apply_attendance_sheet(
    sheet, states: dict[str, TraineeState],
    roster: list[Trainee], out: RunnerOutput,
) -> None:
    expected = [t.trainee_id for t in roster
                if (st := states.get(t.trainee_id)) is not None and st.stage != Stage.DROPPED]
    matched = match_sheet(sheet.rows, roster, expected_ids=expected)
    resolved = resolve_attendance(matched)
    # Everything matching.py refused to guess (Lakshmi twice, unknown names) goes to the human queue.
    out.review_items.extend(sheet_review_items(matched, day=out.day, file=sheet.file))
    out.attendance_conflicts += len(matched.conflicts)
    if matched.missing_ids and getattr(sheet, "skill", None):
        # A vendor sheet that leaves out a roster trainee (Nikhil, day 1): note it, do not invent a value.
        miss = list(matched.missing_ids)
        out.review_items.append(ReviewItem(
            item_id=_rid("missing_from_sheet", sheet.file, ",".join(miss)),
            kind=ReviewKind.MISSING_FROM_SHEET,
            day=out.day,
            summary=f"{sheet.file}: roster trainees not on this sheet: {', '.join(miss)}. "
                    f"Check with the vendor whether they were enrolled.",
            evidence=[Source(file=sheet.file)]))
    apply_resolved_attendance(
        skill=sheet.skill,
        for_date=sheet.on,
        resolved=resolved,
        is_resend=getattr(sheet, "is_resend", False),
        states=states,
        out=out,
        vendor_id=getattr(sheet, "vendor_id", "?"),
    )


# ── 2. Test / retest results ──────────────────────────────────────────────────

def _cert_required(skill: Skill, plan: PlanVersion) -> bool:
    for t in plan.tracks:
        if t.skill == skill and t.required:
            return t.certification_required
    return False


def apply_result_rows(
    skill: Skill,
    for_date: date,
    kind_str: str,              # "test" | "retest"
    rows: list,                 # each row: .trainee_id or .name, .score, .absent
    states: dict[str, TraineeState],
    plan: PlanVersion,
    valid_reason_ids: frozenset[str],
    roster: list[Trainee],
    out: RunnerOutput,
    *,
    vendor_id: str = "?",
) -> None:
    """
    Apply test or retest result rows.  Exported for direct testing.

    Rows from BizTalk already carry abc_trainee_id. Rows from SkillCraft
    only carry a name; match_name() is used as a fallback.

    Facts that come from code, never from the LLM
    ─────────────────────────────────────────────
    • pass / fail     (score >= PASS_MARK)
    • stage target    (decide_result)
    • retest deadline (decide_result)
    • whether a second retest is allowed  (payer rule 7, in decide_result)
    """
    attempt_kind = AttemptKind.TEST if kind_str == "test" else AttemptKind.RETEST
    cert_req = _cert_required(skill, plan)

    for row in rows:
        # Resolve trainee ID: ID column first, name fallback
        tid: str | None = getattr(row, "trainee_id", None)
        if not tid:
            name = getattr(row, "mention", "") or getattr(row, "name", "")
            if name:
                m = match_name(name, roster)
                if m.matched:
                    tid = m.trainee_id
                else:
                    out._note(
                        f"result: unmatched '{name}' in {vendor_id} {kind_str} {for_date}")
                    continue
            else:
                continue

        state = states.get(tid)
        if not state or state.stage == Stage.DROPPED:
            continue

        track = ensure_track(state, skill)
        if track.stage in FINAL_TRACK_STAGES:
            continue

        # Idempotency: skip if this result was already applied
        if any(a.kind == attempt_kind and a.on == for_date for a in track.attempts):
            continue

        score: float | None = getattr(row, "score", None)
        absent: bool = bool(getattr(row, "absent", False))

        # IMPORTANT: call decide_result BEFORE appending the attempt.
        # decide_result checks track.retests_used (counts RETEST attempts already
        # in the list). Appending first makes the first retest look like a second
        # one: retests_used = 1 >= MAX_RETESTS(1) → "second retest not allowed".
        try:
            decision = decide_result(
                track, kind=kind_str, on=for_date,
                score=score, absent=absent,
                valid_reason=tid in valid_reason_ids,
                certification_required=cert_req,
            )
        except ValueError as e:
            out._note(f"result: {tid} {skill.value} decide_result error: {e}")
            continue

        # Record the attempt AFTER the decision
        track.attempts.append(Attempt(
            kind=attempt_kind, on=for_date, score=score, absent=absent,
            source=Source(file=vendor_id, ref=kind_str),
        ))
        out.result_rows += 1

        score_str = str(score) if score is not None else "absent"

        if decision.needs_human:
            out._review(
                item_id=_rid("result", tid, skill.value,
                             for_date.isoformat(), kind_str),
                kind=ReviewKind.POLICY_QUESTION,
                day=out.day, trainee_id=tid,
                summary=(
                    f"{tid} {skill.value} {kind_str} on {for_date}: "
                    f"{decision.reason} (score={score_str})"),
                evidence=[Source(file=vendor_id, ref=kind_str)],
            )
            out._note(
                f"result: {tid} {skill.value} {kind_str} → review: {decision.reason}")

        elif decision.target:
            try:
                r = move_track(track, decision.target, reason=decision.reason)
                if r.changed:
                    out.stage_changes.append(
                        f"{tid} {skill.value}: {r.from_state}→{r.to_state} "
                        f"({score_str}, {kind_str})")
                    if decision.target == TrackStage.RETEST_DUE:
                        out._alert(
                            alert_id=_aid(out.day, AlertKind.TEST_FAILED, tid,
                                          skill.value),
                            day=out.day, kind=AlertKind.TEST_FAILED,
                            severity=Severity.WARN, trainee_id=tid,
                            reason=(
                                f"{skill.value} {kind_str}: score {score}. "
                                f"Free retest by {decision.retest_by}."),
                            rule=f"score < {PASS_MARK}: one free retest within 7 days",
                        )
            except IllegalTransition as e:
                out._note(f"result: cannot move {tid} {skill.value}: {e}")


def _apply_result_sheet(
    sheet,
    states: dict[str, TraineeState],
    plan: PlanVersion,
    read_result: ReadResult,
    roster: list[Trainee],
    out: RunnerOutput,
) -> None:
    kind_str = getattr(sheet, "kind", "test")
    skill: Skill = sheet.skill
    # Trainees who have a valid absence reason in this day's reader output
    valid_reason_ids = frozenset(
        e.trainee_id for e in read_result.events
        if (e.kind == EventKind.VALID_ABSENCE_REASON
            and e.trainee_id
            and not e.needs_review
            and (e.track is None or e.track == skill))
    )
    apply_result_rows(
        skill=skill, for_date=sheet.on, kind_str=kind_str,
        rows=sheet.rows, states=states, plan=plan,
        valid_reason_ids=valid_reason_ids, roster=roster, out=out,
        vendor_id=getattr(sheet, "vendor_id", "?"),
    )


# ── 3. Text events from reader ────────────────────────────────────────────────

# These kinds never change state — they are either handled elsewhere or
# go to the review queue only.
_NO_STATE_CHANGE = frozenset({
    EventKind.HEARSAY_DROP,           # review queue only: "Riya dropped? confirm"
    EventKind.CLIENT_CHANGE_REQUEST,  # graph handles plan versioning
    EventKind.VENDOR_NOTICE,          # logged in trace
    EventKind.PAYER_CONSENT,          # captured as PayerConsent objects by reader
    EventKind.OTHER,
    EventKind.ATTENDANCE,             # from vendor sheets, not text
    EventKind.TEST_RESULT,
    EventKind.RETEST_RESULT,
})


def apply_text_events(
    events: list,
    states: dict[str, TraineeState],
    day: int,
    applied_ids: set[str],
    out: RunnerOutput,
) -> None:
    """
    Apply confirmed events to state counters.  Exported for direct testing.

    What is applied vs. what is not
    ─────────────────────────────────
    Applied:
      NUDGE_SENT         → nudges_sent += 1
      NO_CONTACT         → consecutive_no_contact_days += 1
      CONTACT_MADE       → reset counter, record last_contact_on
      WRITTEN_DROP_NOTICE → drop_proposed flag + review item (coordinator confirms)
      MAYBE_ABSENT       → tentative_flags (Rahul day 3: not an absence)
      VALID_ABSENCE_REASON → tentative_flags (Zoya day 5: used by result processing)
      ROSTER_CORRECTION  → note only (attendance implications come via the RESEND)

    Not applied (see _NO_STATE_CHANGE):
      HEARSAY_DROP, CLIENT_CHANGE_REQUEST, VENDOR_NOTICE, PAYER_CONSENT, OTHER,
      ATTENDANCE, TEST_RESULT, RETEST_RESULT
    """
    for event in events:
        if event.event_id in applied_ids:
            continue
        if event.kind in _NO_STATE_CHANGE:
            applied_ids.add(event.event_id)
            continue
        # Events that go to the review queue only (needs_review with no known trainee)
        if event.needs_review and not event.trainee_id:
            applied_ids.add(event.event_id)
            continue

        tid = event.trainee_id
        if not tid:
            applied_ids.add(event.event_id)
            continue

        state = states.get(tid)
        if not state or state.stage == Stage.DROPPED:
            applied_ids.add(event.event_id)
            continue

        k = event.kind

        if k == EventKind.NUDGE_SENT:
            state.nudges_sent += 1

        elif k == EventKind.NO_CONTACT:
            state.consecutive_no_contact_days += 1

        elif k == EventKind.CONTACT_MADE:
            # CHOICE: only communication resets the counter. An attendance P
            # does not, because a trainee can attend without replying to a nudge.
            state.consecutive_no_contact_days = 0
            state.last_contact_on = event.event_date
            # Also clear today's tentative flags (they contacted us)
            state.tentative_flags = [
                f for f in state.tentative_flags
                if not f.startswith(f"day{day}:")
            ]

        elif k == EventKind.WRITTEN_DROP_NOTICE:
            # CHOICE: set drop_proposed. The graph's approval node calls
            # drop_trainee() after the coordinator confirms.
            if not state.drop_proposed:
                state.drop_proposed = True
                state.drop_reason = "written notice from trainee"
                out.drop_proposals += 1
                out._review(
                    item_id=_rid("drop_notice", tid, str(day)),
                    kind=ReviewKind.DROP_PROPOSAL, day=day, trainee_id=tid,
                    summary=(
                        f"{tid}: written drop notice received (day {day}). "
                        f"Quote: '{event.source.quote}'. "
                        f"Coordinator confirms, then account lead and client "
                        f"are informed."),
                    evidence=[
                        Source(file=event.source.file, quote=event.source.quote)],
                )

        elif k == EventKind.MAYBE_ABSENT:
            # Rahul "may skip tomorrow" — stored, not an absence. Cleared if
            # he attends (via CONTACT_MADE or the next day's vendor sheet).
            flag = (f"day{day}:"
                    f"{event.track.value if event.track else 'any'}:may_skip")
            if flag not in state.tentative_flags:
                state.tentative_flags.append(flag)

        elif k == EventKind.VALID_ABSENCE_REASON:
            # Stored here; _apply_result_sheet reads valid_reason_ids when
            # processing the missed test for this trainee.
            flag = (f"day{day}:"
                    f"{event.track.value if event.track else 'any'}:valid_reason")
            if flag not in state.tentative_flags:
                state.tentative_flags.append(flag)

        elif k == EventKind.ROSTER_CORRECTION:
            out._note(f"roster correction: {tid} day {day}: {event.note}")
            # Nikhil day 2 email → noted. His Computer day-1 absence stays;
            # the RESEND sheet corrects nothing because day 1's SC data
            # doesn't have him at all (he's the missing 20th).

        applied_ids.add(event.event_id)
        out.applied_events += 1


# ── 4. Risk detection → Alerts ────────────────────────────────────────────────

def _session_plan(plan: PlanVersion) -> dict[Skill, int]:
    """Weekday count from track start to end. Used by detect_risks."""
    result: dict[Skill, int] = {}
    for t in plan.tracks:
        if not (t.required and t.start and t.end):
            continue
        d, n = t.start, 0
        while d <= t.end:
            if d.weekday() < 5:
                n += 1
            d += timedelta(days=1)
        result[t.skill] = n
    return result


def _run_risk_detection(
    states: dict[str, TraineeState],
    plan: PlanVersion,
    day: int,
    out: RunnerOutput,
) -> None:
    planned = _session_plan(plan)
    for tid, state in states.items():
        if state.stage in (Stage.DROPPED, Stage.NOT_CLEARED):
            continue
        for f in detect_risks(state, planned):
            out._alert(
                alert_id=_aid(day, f.kind.value, tid,
                               f.skill.value if f.skill else ""),
                day=day, kind=f.kind, severity=f.severity, trainee_id=tid,
                reason=f.reason, rule=f.rule,
            )


# ── 5. Drop evaluation ────────────────────────────────────────────────────────

def _run_drop_evaluation(
    states: dict[str, TraineeState],
    read_result: ReadResult,
    day: int,
    out: RunnerOutput,
) -> None:
    written_ids: set[str] = {
        e.trainee_id for e in read_result.events
        if (e.kind == EventKind.WRITTEN_DROP_NOTICE
            and e.trainee_id and not e.needs_review)
    }
    for tid, state in states.items():
        if state.stage == Stage.DROPPED or state.drop_proposed:
            continue
        proposal = evaluate_drop(state, written_notice=tid in written_ids)
        if proposal.propose:
            state.drop_proposed = True
            state.drop_reason = proposal.reason
            out.drop_proposals += 1
            out._review(
                item_id=_rid("drop_eval", tid, str(day),
                             proposal.basis.value if proposal.basis else ""),
                kind=ReviewKind.DROP_PROPOSAL, day=day, trainee_id=tid,
                summary=(
                    f"{tid}: drop proposed — {proposal.reason}. "
                    f"Coordinator confirms before the account lead and "
                    f"client are notified."),
                evidence=[],
            )


# ── 6. Stage derivation ───────────────────────────────────────────────────────

def _derive_stages(
    states: dict[str, TraineeState],
    plan: PlanVersion,
    out: RunnerOutput,
    *,
    plan_changed: bool = False,
) -> None:
    req = required_skills(plan)
    for tid, state in states.items():
        if state.stage in (Stage.DROPPED, Stage.NOT_CLEARED):
            continue
        try:
            r = apply_derived_stage(state, req, plan_change=plan_changed)
            if r.changed:
                out.stage_changes.append(
                    f"{tid}: overall {r.from_state}→{r.to_state}")
        except IllegalTransition as e:
            out._note(f"derive_stages {tid}: {e}")


# ── Entry point ────────────────────────────────────────────────────────────────

def run_day(
    day_data,                           # DayData from ingest.py
    read_result: ReadResult,
    states: dict[str, TraineeState],
    plan: PlanVersion,
    roster: list[Trainee],
    *,
    applied_event_ids: set[str] | None = None,
    plan_changed: bool = False,         # True on day 3: Logic just added
    tracer: Tracer | None = None,
) -> RunnerOutput:
    """
    Apply one day of data to the state dict (modified in place).
    Returns alerts and review items for the drafter and human queues.

    Call with plan_changed=True on day 3 (Logic added): this lets the
    state machine regress trainees from Ready-for-interview back to
    In-training, which is otherwise not allowed.
    """
    if applied_event_ids is None:
        applied_event_ids = set()

    out = RunnerOutput(day=day_data.day)

    with step(tracer, "runner", day=day_data.day,
                input=f"day {day_data.day} ({getattr(day_data, 'on', getattr(day_data, 'date', '?'))})") as s:

        # 1. Attendance
        for sheet in getattr(day_data, "attendance", []):
            _apply_attendance_sheet(sheet, states, roster, out)
        s.note(f"att: {out.attendance_rows} rows, "
               f"{out.attendance_conflicts} conflicts, "
               f"{out.resend_rows_skipped} resend-skipped")

        # 2. Results
        for sheet in getattr(day_data, "results", []):
            _apply_result_sheet(sheet, states, plan, read_result, roster, out)
        s.note(f"results: {out.result_rows} rows")

        # 3. Text events
        apply_text_events(read_result.events, states, day_data.day,
                          applied_event_ids, out)
        s.note(f"events: {out.applied_events} applied")

        # 4. Risk detection
        _run_risk_detection(states, plan, day_data.day, out)
        s.note(f"alerts: {len(out.alerts)}")

        # 5. Drop evaluation
        _run_drop_evaluation(states, read_result, day_data.day, out)
        s.note(f"drops proposed: {out.drop_proposals}")

        # 6. Stage derivation
        _derive_stages(states, plan, out, plan_changed=plan_changed)
        s.note(f"stage changes: {len(out.stage_changes)}")

        s.output = (
            f"day {day_data.day}: att={out.attendance_rows} "
            f"res={out.result_rows} ev={out.applied_events} "
            f"alerts={len(out.alerts)} drops={out.drop_proposals}"
        )
        s.checks_passed = out.attendance_conflicts == 0

    return out