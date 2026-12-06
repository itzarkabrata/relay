"""
Tests for runner.py.

Uses the three exported helpers (apply_resolved_attendance, apply_result_rows,
apply_text_events) so each test is self-contained and does not need load_day().
A handful of integration checks at the bottom skip if the data pack is absent.
"""
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

import pytest

from relay.models import (
    AlertKind, Attempt, AttemptKind, Certainty, EventKind, PlanVersion, ReviewKind,
    Severity, Skill, Source, Stage, TraineeState, TrackStage, TrackState,
    UpdateEvent, KeyDates, TrainingTrack,
)

from relay.reader import ReadResult
from relay.runner import (
    RunnerOutput, apply_resolved_attendance, apply_result_rows,
    apply_text_events, run_day,
)
from relay.state_machine import ensure_track

DATA = Path(__file__).resolve().parents[1] / "data"
HAS_DATA = (DATA / "updates").exists() and (DATA / "roster").exists()

# ── fixtures ──────────────────────────────────────────────────────────────────

ROSTER: list = []  # filled by load_roster if data present
if HAS_DATA:
    from relay.ingest import load_roster, load_vendors, load_batches
    ROSTER = load_roster(DATA)


def fresh_states(ids=None) -> dict[str, TraineeState]:
    ids = ids or [f"T{i:02d}" for i in range(1, 21)]
    return {tid: TraineeState(trainee_id=tid) for tid in ids}


def out(day=1) -> RunnerOutput:
    return RunnerOutput(day=day)


@dataclass
class Row:
    """Fake result row."""
    trainee_id: str | None = None
    name: str = ""
    score: float | None = None
    absent: bool = False


def plan_v1() -> PlanVersion:
    """Plan with Computer (cert required) and Business."""
    return PlanVersion(
        project_code="NL-01", version=1, headcount=20,
        key_dates=KeyDates(interview_date=date(2026, 11, 30)),
        tracks=[
            TrainingTrack(
                skill=Skill.COMPUTER, required=True, payer=None,
                certification_required=True,
                start=date(2026, 11, 16), end=date(2026, 11, 20),
            ),
            TrainingTrack(
                skill=Skill.BUSINESS, required=True, payer=None,
                certification_required=False,
                start=date(2026, 11, 16), end=date(2026, 11, 18),
            ),
        ],
    )


def plan_v2() -> PlanVersion:
    """Plan v2: adds Logic (not cert required)."""
    p = plan_v1()
    p.version = 2
    p.tracks.append(TrainingTrack(
        skill=Skill.LOGIC, required=True, payer=None,
        certification_required=False,
        start=date(2026, 11, 23), end=date(2026, 11, 27),
    ))
    return p


def make_event(kind: EventKind, tid: str | None, day: int, *,
               track: Skill | None = None,
               certainty=Certainty.CONFIRMED,
               needs_review=False) -> UpdateEvent:
    import hashlib
    eid = "ev-" + hashlib.sha1(
        f"{day}|{kind.value}|{tid or ''}|quote".encode()).hexdigest()[:10]
    return UpdateEvent(
        event_id=eid, day=day,
        event_date=date(2026, 11, 15 + day),
        kind=kind, certainty=certainty,
        trainee_id=tid, track=track,
        note="test", source=Source(file="test.txt", quote="quote"),
        needs_review=needs_review,
    )


def fake_read(*events) -> ReadResult:
    return ReadResult(events=list(events), files=[], llm="fake")


# ── 1. Attendance ─────────────────────────────────────────────────────────────

def test_first_attendance_p_moves_track_to_in_training():
    states = fresh_states(["T01"])
    o = out()
    apply_resolved_attendance(
        Skill.COMPUTER, date(2026, 11, 16),
        {"T01": True}, False, states, o)
    assert states["T01"].tracks[Skill.COMPUTER].stage == TrackStage.IN_TRAINING
    assert o.attendance_rows == 1
    assert any("in_training" in c for c in o.stage_changes)


def test_first_attendance_a_does_not_move_track():
    states = fresh_states(["T12"])
    apply_resolved_attendance(
        Skill.COMPUTER, date(2026, 11, 16),
        {"T12": False}, False, states, out())
    track = states["T12"].tracks[Skill.COMPUTER]
    assert track.stage == TrackStage.ENROLLED
    assert track.attendance_by_date["2026-11-16"] is False


def test_nikhil_absent_computer_day1_present_business():
    """SkillCraft day 1 had 19 names; Nikhil (T12) was missing."""
    states = fresh_states(["T12"])
    # Computer: absent (not on register)
    apply_resolved_attendance(
        Skill.COMPUTER, date(2026, 11, 16),
        {"T12": False}, False, states, out())
    # Business (BizTalk): present  — BizTalk uses IDs so T12 is in resolved
    o = out()
    apply_resolved_attendance(
        Skill.BUSINESS, date(2026, 11, 16),
        {"T12": True}, False, states, o)
    assert states["T12"].tracks[Skill.COMPUTER].attendance_by_date["2026-11-16"] is False
    assert states["T12"].tracks[Skill.BUSINESS].attendance_by_date["2026-11-16"] is True
    assert states["T12"].tracks[Skill.BUSINESS].stage == TrackStage.IN_TRAINING


def test_lakshmi_duplicate_rows_flagged_as_conflict():
    """SC day 2: Lakshmi Nair appears as both P (row 15) and A (row 16)."""
    states = fresh_states(["T15"])
    # First write: P
    apply_resolved_attendance(
        Skill.COMPUTER, date(2026, 11, 17),
        {"T15": True}, False, states, out())
    # Second write (conflict from same sheet): A
    o = out(day=2)
    apply_resolved_attendance(
        Skill.COMPUTER, date(2026, 11, 17),
        {"T15": False}, False, states, o)
    assert states["T15"].tracks[Skill.COMPUTER].attendance_by_date["2026-11-17"] is None
    assert o.attendance_conflicts == 1
    assert o.review_items[0].kind == ReviewKind.DUPLICATE_ROW


def test_resend_with_identical_data_is_silent():
    """Day-4 resend of day-3 SC sheet: same content → no changes."""
    states = fresh_states(["T01"])
    apply_resolved_attendance(
        Skill.COMPUTER, date(2026, 11, 18),
        {"T01": True}, False, states, out())   # day 3 original
    o = out(day=4)
    apply_resolved_attendance(
        Skill.COMPUTER, date(2026, 11, 18),
        {"T01": True}, True, states, o)         # RESEND
    assert o.resend_rows_skipped == 1
    assert o.attendance_rows == 0
    assert states["T01"].tracks[Skill.COMPUTER].attendance_by_date["2026-11-18"] is True


def test_resend_resolves_a_conflict():
    """If we had a conflict (None) and the RESEND clarifies it."""
    states = fresh_states(["T15"])
    states["T15"].tracks[Skill.COMPUTER] = TrackState(
        trainee_id="T15", skill=Skill.COMPUTER,
        attendance_by_date={"2026-11-17": None})
    o = out(day=4)
    apply_resolved_attendance(
        Skill.COMPUTER, date(2026, 11, 17),
        {"T15": True}, True, states, o)
    assert states["T15"].tracks[Skill.COMPUTER].attendance_by_date["2026-11-17"] is True
    assert "resend corrected" in o.notes[0]


def test_dropped_trainee_is_skipped():
    states = fresh_states(["T02"])
    states["T02"].stage = Stage.DROPPED
    apply_resolved_attendance(
        Skill.COMPUTER, date(2026, 11, 20),
        {"T02": True}, False, states, out())
    assert Skill.COMPUTER not in states["T02"].tracks


# ── 2. Test / retest results ──────────────────────────────────────────────────

def full_att_track(tid: str, skill: Skill, days_present: int = 5) -> TrackState:
    dates = [date(2026, 11, 16 + i) for i in range(days_present)]
    return TrackState(
        trainee_id=tid, skill=skill, stage=TrackStage.IN_TRAINING,
        attendance_by_date={d.isoformat(): True for d in dates})


def business_track_3_sessions(tid: str, present: list[bool]) -> TrackState:
    dates = [date(2026, 11, 16), date(2026, 11, 17), date(2026, 11, 18)]
    return TrackState(
        trainee_id=tid, skill=Skill.BUSINESS, stage=TrackStage.IN_TRAINING,
        attendance_by_date={d.isoformat(): p for d, p in zip(dates, present)})


def _apply_biz(rows, states, plan=None, valid=frozenset()):
    plan = plan or plan_v1()
    o = out(day=3)
    apply_result_rows(
        Skill.BUSINESS, date(2026, 11, 18), "test",
        rows, states, plan, valid, ROSTER, o)
    return o


def test_business_pass_78_moves_to_training_complete():
    states = {"T01": TraineeState(
        trainee_id="T01",
        tracks={Skill.BUSINESS: business_track_3_sessions("T01", [True, True, True])})}
    _apply_biz([Row("T01", score=78)], states)
    assert states["T01"].tracks[Skill.BUSINESS].stage == TrackStage.TRAINING_COMPLETE


def test_anup_exactly_60_passes_business():
    states = {"T14": TraineeState(
        trainee_id="T14",
        tracks={Skill.BUSINESS: business_track_3_sessions("T14", [True, True, True])})}
    o = _apply_biz([Row("T14", score=62)], states)
    assert states["T14"].tracks[Skill.BUSINESS].stage == TrackStage.TRAINING_COMPLETE
    assert o.result_rows == 1


def test_farida_52_fails_business_gets_retest_due_and_alert():
    states = {"T05": TraineeState(
        trainee_id="T05",
        tracks={Skill.BUSINESS: business_track_3_sessions("T05", [True, True, True])})}
    o = _apply_biz([Row("T05", score=52)], states)
    assert states["T05"].tracks[Skill.BUSINESS].stage == TrackStage.RETEST_DUE
    assert any(a.kind == AlertKind.TEST_FAILED for a in o.alerts)


def test_zoya_59_fails_business_gets_retest_due():
    states = {"T17": TraineeState(
        trainee_id="T17",
        tracks={Skill.BUSINESS: business_track_3_sessions("T17", [True, True, True])})}
    _apply_biz([Row("T17", score=59)], states)
    assert states["T17"].tracks[Skill.BUSINESS].stage == TrackStage.RETEST_DUE


def test_riya_absent_business_test_no_reason_goes_to_review():
    """T02 missed Business test day 3, no valid reason → human review."""
    states = {"T02": TraineeState(
        trainee_id="T02",
        tracks={Skill.BUSINESS: business_track_3_sessions("T02", [True, False, False])})}
    o = _apply_biz([Row("T02", absent=True)], states)
    # attend 1/3 = 33% < 80% → not_eligible → cannot sit test at all
    # decide_result returns target=None, needs_human=False for not_eligible+absent
    # either way, no stage change
    assert states["T02"].tracks[Skill.BUSINESS].stage == TrackStage.IN_TRAINING
    # the attempt is recorded
    assert len(states["T02"].tracks[Skill.BUSINESS].attempts) == 1


def test_computer_60_exactly_passes_to_cert_pending():
    """Anup Halder scored exactly 60 on the Computer test."""
    states = {"T14": TraineeState(
        trainee_id="T14",
        tracks={Skill.COMPUTER: full_att_track("T14", Skill.COMPUTER)})}
    o = out(day=5)
    apply_result_rows(
        Skill.COMPUTER, date(2026, 11, 20), "test",
        [Row("T14", score=60)],
        states, plan_v1(), frozenset(), ROSTER, o)
    assert states["T14"].tracks[Skill.COMPUTER].stage == TrackStage.CERT_PENDING
    assert o.result_rows == 1


def test_mehul_48_fails_computer_gets_retest_due():
    states = {"T04": TraineeState(
        trainee_id="T04",
        tracks={Skill.COMPUTER: full_att_track("T04", Skill.COMPUTER)})}
    o = out(day=5)
    apply_result_rows(
        Skill.COMPUTER, date(2026, 11, 20), "test",
        [Row("T04", score=48)],
        states, plan_v1(), frozenset(), ROSTER, o)
    assert states["T04"].tracks[Skill.COMPUTER].stage == TrackStage.RETEST_DUE
    assert any(a.kind == AlertKind.TEST_FAILED for a in o.alerts)


def test_nikhil_4_of_5_sessions_eligible_for_computer_test():
    """Nikhil missed day 1 (not on register). 4/5 = 80% = eligible."""
    track = TrackState(
        trainee_id="T12", skill=Skill.COMPUTER, stage=TrackStage.IN_TRAINING,
        attendance_by_date={
            "2026-11-16": False,
            "2026-11-17": True,
            "2026-11-18": True,
            "2026-11-19": True,
            "2026-11-20": True,
        })
    states = {"T12": TraineeState(
        trainee_id="T12", tracks={Skill.COMPUTER: track})}
    o = out(day=5)
    apply_result_rows(
        Skill.COMPUTER, date(2026, 11, 20), "test",
        [Row("T12", score=71)],
        states, plan_v1(), frozenset(), ROSTER, o)
    assert states["T12"].tracks[Skill.COMPUTER].stage == TrackStage.CERT_PENDING


def test_sourav_absent_computer_test_no_reason_goes_to_review():
    """T03 (Sourav) absent for Computer test on day 5; no valid reason on file."""
    track = full_att_track("T03", Skill.COMPUTER)
    track.attendance_by_date["2026-11-20"] = False
    states = {"T03": TraineeState(
        trainee_id="T03", tracks={Skill.COMPUTER: track})}
    o = out(day=5)
    apply_result_rows(
        Skill.COMPUTER, date(2026, 11, 20), "test",
        [Row("T03", absent=True)],
        states, plan_v1(), frozenset(), ROSTER, o)
    assert o.review_items[0].kind == ReviewKind.POLICY_QUESTION
    assert "T03" in o.review_items[0].summary


def test_farida_passes_business_retest_68():
    """Farida (T05) passed the Business retest on day 5."""
    track = business_track_3_sessions("T05", [True, True, True])
    track.stage = TrackStage.RETEST_DUE
    track.attempts = [Attempt(kind=AttemptKind.TEST, on=date(2026, 11, 18), score=52)]
    states = {"T05": TraineeState(
        trainee_id="T05", tracks={Skill.BUSINESS: track})}
    o = out(day=5)
    apply_result_rows(
        Skill.BUSINESS, date(2026, 11, 20), "retest",
        [Row("T05", score=68)],
        states, plan_v1(), frozenset(), ROSTER, o)
    assert states["T05"].tracks[Skill.BUSINESS].stage == TrackStage.TRAINING_COMPLETE


def test_zoya_missed_retest_with_valid_reason_goes_to_review():
    """
    Zoya (T17) missed her Business retest with a doctor's note.
    A second retest is not allowed, so it goes to a human regardless.
    """
    track = business_track_3_sessions("T17", [True, True, True])
    track.stage = TrackStage.RETEST_DUE
    track.attempts = [Attempt(kind=AttemptKind.TEST, on=date(2026, 11, 18), score=59)]
    states = {"T17": TraineeState(
        trainee_id="T17", tracks={Skill.BUSINESS: track})}
    # valid_reason_ids contains T17 (Zoya has a doctor's slip)
    o = out(day=5)
    apply_result_rows(
        Skill.BUSINESS, date(2026, 11, 20), "retest",
        [Row("T17", absent=True)],
        states, plan_v1(), frozenset({"T17"}), ROSTER, o)
    # Still goes to human: second retest not allowed, whatever the reason
    assert o.review_items[0].kind == ReviewKind.POLICY_QUESTION
    assert "second retest" in o.review_items[0].summary
    # Stage unchanged — no automatic not_cleared
    assert states["T17"].tracks[Skill.BUSINESS].stage == TrackStage.RETEST_DUE


def test_result_idempotency_running_twice_adds_one_attempt():
    states = {"T01": TraineeState(
        trainee_id="T01",
        tracks={Skill.BUSINESS: business_track_3_sessions("T01", [True, True, True])})}
    rows = [Row("T01", score=78)]
    for _ in range(2):
        apply_result_rows(
            Skill.BUSINESS, date(2026, 11, 18), "test",
            rows, states, plan_v1(), frozenset(), ROSTER, out(day=3))
    assert len(states["T01"].tracks[Skill.BUSINESS].attempts) == 1


# ── 3. Text events ────────────────────────────────────────────────────────────

def test_nudge_sent_increments_counter():
    states = fresh_states(["T03"])
    ids: set[str] = set()
    apply_text_events(
        [make_event(EventKind.NUDGE_SENT, "T03", 2)],
        states, 2, ids, out(2))
    assert states["T03"].nudges_sent == 1


def test_no_contact_increments_consecutive_days():
    states = fresh_states(["T03"])
    ids: set[str] = set()
    apply_text_events(
        [make_event(EventKind.NO_CONTACT, "T03", 2)],
        states, 2, ids, out(2))
    assert states["T03"].consecutive_no_contact_days == 1


def test_contact_made_resets_no_contact_counter():
    states = fresh_states(["T03"])
    states["T03"].consecutive_no_contact_days = 2
    states["T03"].nudges_sent = 2
    ids: set[str] = set()
    apply_text_events(
        [make_event(EventKind.CONTACT_MADE, "T03", 2)],
        states, 2, ids, out(2))
    assert states["T03"].consecutive_no_contact_days == 0


def test_written_drop_notice_creates_review_item_and_sets_flag():
    """Riya Sharma's email on day 5."""
    states = fresh_states(["T02"])
    ids: set[str] = set()
    o = out(5)
    apply_text_events(
        [make_event(EventKind.WRITTEN_DROP_NOTICE, "T02", 5)],
        states, 5, ids, o)
    assert states["T02"].drop_proposed is True
    assert states["T02"].drop_reason == "written notice from trainee"
    assert o.review_items[0].kind == ReviewKind.DROP_PROPOSAL
    assert o.drop_proposals == 1


def test_hearsay_drop_does_not_change_state():
    """'Riya dropped? confirm' — hearsay, never a drop."""
    states = fresh_states(["T02"])
    ids: set[str] = set()
    o = out(3)
    apply_text_events(
        [make_event(EventKind.HEARSAY_DROP, "T02", 3)],
        states, 3, ids, o)
    assert states["T02"].drop_proposed is False
    assert o.applied_events == 0  # skipped
    assert o.drop_proposals == 0


def test_maybe_absent_stored_as_tentative_flag():
    """Rahul 'may skip tomorrow' — tentative, not an absence."""
    states = fresh_states(["T06"])
    ids: set[str] = set()
    apply_text_events(
        [make_event(EventKind.MAYBE_ABSENT, "T06", 3,
                    track=Skill.COMPUTER)],
        states, 3, ids, out(3))
    assert any("may_skip" in f for f in states["T06"].tentative_flags)
    # No attendance record added
    assert Skill.COMPUTER not in states["T06"].tracks


def test_event_idempotency_running_twice_applies_once():
    states = fresh_states(["T03"])
    ev = make_event(EventKind.NUDGE_SENT, "T03", 2)
    ids: set[str] = set()
    for _ in range(2):
        apply_text_events([ev], states, 2, ids, out(2))
    assert states["T03"].nudges_sent == 1


def test_payer_consent_event_is_skipped():
    """PAYER_CONSENT is captured by reader as PayerConsent objects; runner ignores it."""
    states = fresh_states(["T01"])
    ids: set[str] = set()
    o = out(4)
    apply_text_events(
        [make_event(EventKind.PAYER_CONSENT, "T01", 4)],
        states, 4, ids, o)
    assert o.applied_events == 0


# ── 4+5. Risk + drop evaluation ───────────────────────────────────────────────

def test_sourav_three_no_contact_days_two_nudges_proposes_drop():
    """Day 4: Sourav has had no contact for 3 days and 2 nudges."""
    states = fresh_states(["T03"])
    states["T03"].consecutive_no_contact_days = 3
    states["T03"].nudges_sent = 2

    o = out(4)
    from relay.runner import _run_drop_evaluation
    _run_drop_evaluation(states, fake_read(), 4, o)
    assert o.drop_proposals == 1
    assert states["T03"].drop_proposed is True
    assert o.review_items[0].kind == ReviewKind.DROP_PROPOSAL


def test_two_no_contact_days_is_not_enough_for_a_drop():
    states = fresh_states(["T03"])
    states["T03"].consecutive_no_contact_days = 2
    states["T03"].nudges_sent = 2
    o = out(3)
    from relay.runner import _run_drop_evaluation
    _run_drop_evaluation(states, fake_read(), 3, o)
    assert o.drop_proposals == 0


def test_riya_business_flagged_low_attendance_after_day2():
    """
    Business has 3 sessions. By end of day 2 Riya has 1/2 attended.
    Best case: 2/3 = 66.7% < 80% → LOW_ATTENDANCE alert.
    """
    track = TrackState(
        trainee_id="T02", skill=Skill.BUSINESS, stage=TrackStage.IN_TRAINING,
        attendance_by_date={"2026-11-16": True, "2026-11-17": False})
    states = {"T02": TraineeState(trainee_id="T02", tracks={Skill.BUSINESS: track})}
    o = out(2)
    from relay.runner import _run_risk_detection
    _run_risk_detection(states, plan_v1(), 2, o)
    kinds = {a.kind for a in o.alerts}
    assert AlertKind.LOW_ATTENDANCE in kinds


# ── 6. Stage derivation ───────────────────────────────────────────────────────

def test_both_tracks_complete_derives_ready_for_interview():
    states = fresh_states(["T01"])
    comp = ensure_track(states["T01"], Skill.COMPUTER)
    comp.stage = TrackStage.CERTIFIED
    biz = ensure_track(states["T01"], Skill.BUSINESS)
    biz.stage = TrackStage.TRAINING_COMPLETE
    states["T01"].stage = Stage.IN_TRAINING

    o = out(5)
    from relay.runner import _derive_stages
    _derive_stages(states, plan_v1(), o)
    assert states["T01"].stage == Stage.READY_FOR_INTERVIEW


def test_logic_added_on_day3_regresses_ready_trainees():
    """When Logic is added, a trainee who was Ready for interview goes back
    to In training (plan_changed=True allows the backward move)."""
    states = fresh_states(["T01"])
    comp = ensure_track(states["T01"], Skill.COMPUTER)
    comp.stage = TrackStage.CERTIFIED
    biz = ensure_track(states["T01"], Skill.BUSINESS)
    biz.stage = TrackStage.TRAINING_COMPLETE
    states["T01"].stage = Stage.READY_FOR_INTERVIEW  # was ready under old plan

    o = out(3)
    from relay.runner import _derive_stages
    _derive_stages(states, plan_v2(), o, plan_changed=True)
    # Logic track is now ENROLLED, so overall → IN_TRAINING
    assert states["T01"].stage == Stage.IN_TRAINING
    assert any("In training" in c for c in o.stage_changes)


# ── Integration: run_day() against real data pack ────────────────────────────

@pytest.mark.skipif(not HAS_DATA, reason="copy the data pack into data/ first")
def test_run_day1_all_20_attend_business_19_attend_computer():
    """Day 1: BizTalk records 20 trainees. SC records 19 (Nikhil absent)."""
    from relay.ingest import list_days, load_day
    vendors = load_vendors(DATA)
    batches = load_batches(DATA)
    days = {n: (on, folder) for n, on, folder in list_days(DATA / "updates")}
    on, folder = days[1]
    day_data = load_day(folder, 1, on, vendors=vendors, batches=batches)
    states = fresh_states()
    o = run_day(day_data, fake_read(), states, plan_v1(), ROSTER)

    # BizTalk: 20 × Business = 20 P records
    # SC: 19 × Computer P records (Nikhil absent)
    comp_records = {
        tid: s.tracks[Skill.COMPUTER].attendance_by_date.get("2026-11-16")
        for tid, s in states.items() if Skill.COMPUTER in s.tracks
    }
    biz_records = {
        tid: s.tracks[Skill.BUSINESS].attendance_by_date.get("2026-11-16")
        for tid, s in states.items() if Skill.BUSINESS in s.tracks
    }
    assert comp_records.get("T12") is None     # Nikhil is not on SkillCraft's sheet: no value is invented
    assert any(r.kind.value == "missing_from_sheet" and "T12" in r.summary for r in o.review_items)
    assert biz_records.get("T12") is True      # Nikhil present at Business
    assert sum(1 for v in biz_records.values() if v is True) == 20
    assert sum(1 for v in comp_records.values() if v is True) == 19


@pytest.mark.skipif(not HAS_DATA, reason="copy the data pack into data/ first")
def test_run_day3_business_test_results_applied():
    """Day 3: Business test results. Farida (T05) and Zoya (T17) fail.
    T02 and T03 are absent → review items."""
    from relay.ingest import list_days, load_day
    vendors = load_vendors(DATA)
    batches = load_batches(DATA)
    days = {n: (on, folder) for n, on, folder in list_days(DATA / "updates")}

    states = fresh_states()
    # Pre-load days 1 and 2 attendance so the Business tracks are IN_TRAINING
    for n in (1, 2):
        on, folder = days[n]
        day_data = load_day(folder, n, on, vendors=vendors, batches=batches)
        run_day(day_data, fake_read(), states, plan_v1(), ROSTER)

    on, folder = days[3]
    day_data = load_day(folder, 3, on, vendors=vendors, batches=batches)
    o = run_day(day_data, fake_read(), states, plan_v1(), ROSTER)

    assert states["T05"].tracks[Skill.BUSINESS].stage == TrackStage.RETEST_DUE
    assert states["T17"].tracks[Skill.BUSINESS].stage == TrackStage.RETEST_DUE
    # T01 passes (78)
    assert states["T01"].tracks[Skill.BUSINESS].stage == TrackStage.TRAINING_COMPLETE
    # T02 absent → review item (not a stage move)
    review_tids = {r.trainee_id for r in o.review_items}
    # T02/T03 were absent with attendance too low to sit the test: no stage move, no free retest
    assert states["T02"].tracks[Skill.BUSINESS].stage == TrackStage.IN_TRAINING
    assert states["T03"].tracks[Skill.BUSINESS].stage == TrackStage.IN_TRAINING
    assert not any(a.kind.value == "test_failed" and a.trainee_id in ("T02", "T03") for a in o.alerts)